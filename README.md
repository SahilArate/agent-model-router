# Agent Model Router

![CI](https://github.com/SahilArate/agent-model-router/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Docker ready](https://img.shields.io/badge/docker-compose-2496ED)

**Choosing the right LLM for every agent call, so output quality stays high and cost stays low.**

When several agents cooperate inside one application, each of them makes LLM calls with very different needs. A planner that must emit valid JSON, a worker extracting a number from an invoice, and a synthesizer writing a final answer do not need the same model. Sending everything to the strongest model wastes money. Sending everything to the cheapest model ships wrong answers. This project is a routing layer that decides, per call, which model to use, checks the result, and escalates only when the evidence says it must.

It is built as a working system rather than a diagram: a routing engine, a verification pipeline, a bounded multi-agent workflow, an OpenAI-compatible gateway, an HTTP API, a live dashboard, and a reproducible benchmark that measures whether the routing actually helps.

![Dashboard: a live run showing each agent, the model it received and why](docs/images/dashboard-run.png)

**Live demo:** [agent-model-router.vercel.app](https://agent-model-router.vercel.app) (the API runs on free hosting and sleeps when idle, so the first request can take up to a minute).

### At a glance

| | Simulated benchmark (tests the method) | Real models (Groq workers, Gemini or Groq judge) |
|---|---|---|
| **Quality** | 97.1% vs 97.5% for always-strongest (p = 0.58, indistinguishable) | 59/60 coding tasks correct with routing and a judge |
| **Cost** | About 8% cheaper per success than always-strongest | A judge can erase the saving: verifying every coding answer cost more than using the strong model |
| **Wrong answers shipped** | 1.0%, against 32% for cheap-only | Judge `gpt-oss-120b` caught 39/39 wrong answers; `gemini-3.5-flash-lite` caught 73% |

The real-model column is small (20 to 60 tasks per run, free-tier models) and is reported with its limits in [`docs/LIVE_VALIDATION.md`](docs/LIVE_VALIDATION.md).

### What's inside

- **Evidence-based routing:** the cheapest model whose measured quality lower bound clears the risk floor.
- **Verified answers only:** free deterministic checks first (arithmetic, Python syntax, JSON), then an independent judge. A proven answer skips the judge.
- **OpenAI-compatible gateway:** change one `base_url`. Supports streaming, API-key auth and a hard cost limit per request.
- **Shadow mode:** keep your current model's answers while the router reports what it would have saved.
- **PII guardrail:** prompts containing emails, phone numbers, cards, Aadhaar or PAN only go to models approved for sensitive data.
- **Savings dashboard:** every call is logged (numbers only, never prompts) and compared with always using the strongest model.
- **Dashboards:** Overview, Savings, Live run, Models and Benchmark, in a dark or light theme.
- **Docker Compose, a 3-job CI pipeline and 360+ automated tests.**

---

## Contents

- [Agent Model Router](#agent-model-router)
    - [At a glance](#at-a-glance)
    - [What's inside](#whats-inside)
  - [Contents](#contents)
  - [1. The problem](#1-the-problem)
  - [2. The approach in one page](#2-the-approach-in-one-page)
  - [3. Architecture](#3-architecture)
    - [What each layer is responsible for](#what-each-layer-is-responsible-for)
    - [One call, step by step](#one-call-step-by-step)
  - [4. How one call is decided](#4-how-one-call-is-decided)
  - [5. Results](#5-results)
    - [What the numbers say](#what-the-numbers-say)
    - [The saving depends on the judge, and the benchmark shows it](#the-saving-depends-on-the-judge-and-the-benchmark-shows-it)
    - [Results on real models](#results-on-real-models)
  - [6. Quick start](#6-quick-start)
  - [7. OpenAI-compatible gateway](#7-openai-compatible-gateway)
    - [Safety rules](#safety-rules)
    - [Verification order](#verification-order)
    - [PII guardrail](#pii-guardrail)
    - [Shadow mode](#shadow-mode)
    - [Streaming](#streaming)
    - [Request history](#request-history)
  - [8. Using real models](#8-using-real-models)
  - [9. Repository layout](#9-repository-layout)
  - [10. API](#10-api)
  - [11. Configuration](#11-configuration)
  - [12. Honest limitations](#12-honest-limitations)
  - [13. Further reading](#13-further-reading)

---

## 1. The problem

> *Multiple agents are interacting in an application. How do you make sure the right LLM is being used, so that the output is best and the cost is least?*

The question hides three separate difficulties.

**Quality and cost pull in opposite directions.** The strongest model is the safest default and also the most expensive by one to two orders of magnitude. A cheap model is fine for easy work and fails silently on hard work. "Right" is therefore not a fixed model, it is a model that depends on the agent, the kind of task, how hard this instance is, and how costly a mistake would be.

**Multi-agent systems multiply the stakes.** An error from an early agent is consumed by every later agent. A small planner mistake becomes a wrong plan, which becomes wrong worker output, which becomes a confident wrong answer. Cost also compounds: one user request can trigger many calls, retries and escalations, so a naive "just retry with a better model" loop can burn a budget quickly.

**Nobody can see which model is "good enough".** Provider benchmarks describe models in general. They do not describe *your* tasks. A routing rule written from intuition ("use the small model for extraction") is a guess, goes stale when prices and models change, and cannot be defended in a review.

So the real task is not to pick a model. It is to build a decision process that is **measured, conservative, explainable, and bounded**.

## 2. The approach in one page

The problem is treated as a constrained optimisation, solved per call:

```
minimise    expected cost of the whole workflow
subject to  probability the output is correct  ≥  a floor that depends on risk
            hard rules: privacy, context size, tool support, provider allow-list, budget
```

Four ideas make that practical.

1. **Measure, do not assume.** Each model's success rate is tracked per *agent role × task category* as a Beta distribution. Routing uses the *lower* credible bound (5th percentile), so a model with a lucky streak on little data cannot beat a model with solid evidence. Sample sizes are visible everywhere.
2. **Cheapest model that is provably good enough.** Among the models allowed by the hard rules, pick the cheapest whose lower bound clears the quality floor for that call's risk level (0.80 low, 0.90 medium, 0.95 high).
3. **Verify, then escalate or abstain.** Every output passes a verification pipeline ordered cheapest-first: free deterministic checks, then an independent judge. A failed output escalates to the next tier with the failure evidence attached. If output cannot be verified, or no stronger model remains, the system abstains instead of guessing.
4. **Bound everything.** A per-workflow budget caps cost and call count, the escalation path is finite, and a provider failure falls back to another model. There is no unbounded loop.

Risk changes the strategy, not just a threshold. Low-risk work may start cheap and rely on verification. Medium and high risk work with no proof of capability goes straight to the strongest model with an independent judge, because a wrong answer there costs more than the saving. A model that has not yet proven itself on a kind of task is never trusted on format checks alone: the judge runs for it at every risk level, and only a model with a measured track record at low risk may skip it.

## 3. Architecture

![System architecture](docs/images/architecture.png)

The design has one rule that everything else depends on: **no agent talks to a model directly**. Every call goes through the routed executor, which routes, generates, verifies and decides, under a budget. That single choke point is what makes cost, quality and safety enforceable instead of aspirational. The OpenAI-compatible gateway uses the same executor, so outside applications get the same guarantees.

### What each layer is responsible for

| Layer | Responsibility | Why it is separate |
|---|---|---|
| Model catalog | Facts about models: price, context window, tool and structured-output support, whether approved for sensitive data, enabled or not | Prices change often; they belong in data, not code. Models with unverified prices ship disabled. |
| Capability registry | What we *measured* about each model on each kind of task | Quality evidence is a different thing from a price list and is updated by a different process (the benchmark). |
| Router | Pure decision logic: given a request, return a model, a fallback chain and a written reason | Pure functions are easy to test exhaustively and to explain. |
| LLM client | One place that calls providers and records tokens, latency and cost | Cost accounting must be uniform or comparisons are meaningless. |
| Verification | Decides whether an output is acceptable | Separating "generate" from "judge" is what makes cheap-first safe. |
| Routed executor | The bounded loop: route, generate, verify, accept, escalate or abstain | The only code allowed to call a model, so no call can bypass routing or budgeting. |
| Workflow and agents | Planner, workers, synthesizer, context compression between hops | The application a real team would already have; routing plugs in underneath it. |
| Gateway | Translates the OpenAI chat format to routed calls and back, with auth, limits and guardrails | Lets any existing OpenAI client use the router without code changes. |
| History | Logs each call's model, cost and baseline (never prompts) | Turns "it saves money" into a number you can read. |
| Benchmark | Measures all of the above against ground truth, with significance tests | Without measurement the routing is just another opinion. |

### One call, step by step

```mermaid
sequenceDiagram
    autonumber
    participant W as Workflow agent
    participant X as Routed executor
    participant R as Router
    participant M as LLM client
    participant V as Verifier

    W->>X: CallSpec (agent, task type, risk, prompt, checks)
    X->>R: route(request)
    R-->>X: model, fallback chain, written reason
    loop until accepted, abstained, or budget spent
        X->>M: complete(model, messages)
        M-->>X: text, tokens, cost, latency
        X->>V: free checks, then judge if needed
        alt verification passes
            X-->>W: accepted output and full trace
        else fails and a stronger model remains
            X->>X: escalate with the failure evidence
        else cannot verify, or nothing stronger left
            X-->>W: abstain
        end
    end
```

## 4. How one call is decided

```mermaid
flowchart TD
    S["Call arrives:<br/>agent, task type, risk, size"] --> A{"Stage A<br/>any model left after<br/>hard constraints?"}
    A -- "no" --> AB["Abstain with every<br/>rejection reason"]
    A -- "yes" --> B{"Stage B<br/>a model's lower bound<br/>clears the risk floor?"}
    B -- "yes" --> P["PROVEN<br/>use the cheapest such model"]
    B -- "no" --> L{"Risk is low?"}
    L -- "yes" --> K{"Does cheap-first beat<br/>going straight to the next tier?"}
    K -- "yes" --> CF["CHEAP FIRST<br/>cheapest model, verify"]
    K -- "no" --> DU["DIRECT UPGRADE<br/>skip the cheap model"]
    L -- "no" --> ST["STRONGEST<br/>strongest model and<br/>independent judge"]
    P --> V["Verify output"]
    CF --> V
    DU --> V
    ST --> V
    V -- "pass" --> OK["Accept"]
    V -- "fail, stronger model left" --> E["Escalate with failure evidence"]
    E --> V
    V -- "could not verify, or none left" --> AB2["Abstain, hand to a human"]
```

The cheap-first decision is a calculation, not a belief. Trying a cheap model first costs

```
E[cost] = c_cheap + c_verify + P(escalate) · (c_strong + c_verify)
```

and only beats going directly to the stronger model when that is smaller than `c_strong + c_verify`. The router evaluates this with the measured failure rate of the cheap model and skips the cheap step when it would lose.

## 5. Results

The benchmark runs five strategies on the same tasks and scores every answer against exact ground truth. After the simulated results below, [real-model results](#results-on-real-models) show where the method meets reality.

> **What is simulated.** The models are simulated: their skill per task category and difficulty, and the judge's accuracy, are stated assumptions in [`world.py`](backend/app/benchmark/world.py) and [`verifiers.py`](backend/app/benchmark/verifiers.py). The results therefore show that the *method* works and how it behaves, not how any specific commercial model performs. The harness is the same one real models plug into.

**Setup:** 1,000 generated tasks across five categories and three difficulties, split 40 / 20 / 40 into train, validation and held-out test, stratified. Capability profiles are learned on train only, the low-risk floor is tuned on validation only, and every number below is measured once on the 415 held-out tasks, repeated 5 times with different random draws.

| Strategy | Success rate (95% CI) | Cost per success | Wrong but accepted | Escalated |
|---|---|---|---|---|
| Fixed cheap model | 68.0% (66.0 – 70.0) | $0.0000126 | 32.0% | – |
| Complexity-only routing | 84.9% (83.3 – 86.3) | $0.000524 | 15.1% | – |
| Fixed strongest model | 97.5% (96.7 – 98.1) | $0.000771 | 2.5% | – |
| Router, cold start (no profiles) | 97.2% (96.3 – 97.8) | $0.000784 | 0.7% | 8.0% |
| **Router, learned profiles** | **97.1% (96.3 – 97.7)** | **$0.000709** | **1.0%** | 13.4% |

### What the numbers say

- **Quality matches the strongest model.** Against always using the strongest model, the success difference is −0.4 points (95% CI −1.3 to +0.5, McNemar p = 0.58): statistically indistinguishable.
- **Cost per success is lower**, by about 8% (paired bootstrap CI excludes zero). Learning the profiles is worth almost 10% on its own: the cold-start router reaches the same quality at $0.000784.
- **Far fewer wrong answers reach the user.** The cheap-only baseline returns a wrong answer one time in three and does not know it. The router's verification and escalation cut that to about 1%.
- **Routing by prompt complexity alone is not enough.** It is 12 points worse in success than the router (p < 0.001) because difficulty depends on the task type, not on prompt length.
- **The router adapts per category.** Extraction and summarization are mostly answered by the small model, reasoning and coding mostly by mid and frontier.

### The saving depends on the judge, and the benchmark shows it

Verification is not free. How much the router saves depends on what the judge costs and how well it catches mistakes:

| Judge assumption | Router success | Strongest model | Wrong but accepted | Cost saving |
|---|---|---|---|---|
| Mid-tier judge, catches 85% (main result) | 97.1% | 97.5% | 1.0% | +8.0% |
| Cheap judge, catches 70% | 95.3% | 97.5% | 1.9% | +48.7% |
| Cheap judge, catches 50% | 94.7% | 97.5% | 1.5% | +37.5% |
| Mid-tier judge, catches 60% | 94.9% | 97.5% | 1.2% | −3.2% |

A cheap judge unlocks large savings but lets a few more errors through. An expensive, weak judge can make the router cost *more* than the strongest model. The judge is part of the system and has to be measured like everything else.

![Benchmark tab of the dashboard](docs/images/dashboard-benchmark.png)

### Results on real models

The simulated benchmark proves the method. These runs check it on real models: two Groq models as workers (`gpt-oss-20b` cheap, `gpt-oss-120b` strong) and a judge from a different provider. Everything ran on free tiers; costs are what the calls would cost at list price.

**Which judge catches mistakes?** Both saw the same 80 items (40 tasks, each with its right answer and a plausible wrong one).

| Judge | Catches wrong answers | Wrongly rejects right answers |
|---|---|---|
| `gpt-oss-120b` | 39/39 (100%, 95% CI 91–100%) | 0/40 (0%) |
| `gemini-3.5-flash-lite` | 29/40 (73%, 95% CI 57–84%) | 2/40 (5%) |

The weaker judge was weakest on coding (2/8 caught), which is where verification matters most. A judge cannot verify what it cannot solve.

**What does verification cost?** Coding tasks, per correct answer:

| Setup | Cost per success | Correct |
|---|---|---|
| `gpt-oss-20b` alone, no judge | $0.000107 | 19/20 |
| `gpt-oss-120b` alone, no judge | $0.000201 | 19/20 |
| Router with the `flash-lite` judge | $0.000248 | 59/60 |

The router gave the most correct answers, but on coding the judge call cost more than simply using the strong model. This confirms the sensitivity table above: the judge is part of the system and has to be measured. That finding led to the gateway's [free deterministic checks](#verification-order): arithmetic, Python syntax and JSON are verified at no cost, and a proven answer skips the judge entirely.

**What went wrong, and what it taught.** On one task the judge rejected a correct answer, so the router escalated and the stronger model returned an empty reply. That pointed to the token budget being cut off as the more likely cause of many escalations. Details are in [`docs/LIVE_VALIDATION.md`](docs/LIVE_VALIDATION.md).

*Limits:* 20 to 60 tasks per run, one synthetic task family with exact answers, synthetic wrong answers in the judge test, and free-tier models whose availability shaped the setup.

## 6. Quick start

Requirements: Python 3.11+, Node 20+. Run all backend commands from the `backend/` folder. The `python -m` form works everywhere, including locked-down Windows machines that block `.exe` launchers.

**Backend** (Windows `cmd` shown; on macOS or Linux activate with `source .venv/bin/activate`):

```
cd backend
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m uvicorn app.main:app --reload
```

API docs open at http://localhost:8000/docs.

**Dashboard:**

```
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. The Live run tab uses simulated models, so it is free and works offline.

**Reproduce the benchmark** (about 45 seconds, writes `data/benchmark_results.json` and `data/capability_profiles.json`):

```
cd backend
python -m app.benchmark.cli
```

Options: `--tasks 1000 --repeats 5 --seed 0 --no-sensitivity`. The run is fully deterministic for a given seed.

**Run everything with Docker:**

```bash
copy backend\.env.example backend\.env   # optional: add API keys for live mode (Windows)
# cp backend/.env.example backend/.env   # macOS / Linux
docker compose up --build
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:5173 |
| API | http://localhost:8000 (interactive docs at `/docs`) |

Simulated mode needs no API keys. The first build is slow because `litellm` is a large dependency; later builds reuse the cache. Stop everything with `docker compose down`.

**Dashboards:** *Overview* (headline results), *Savings* (cost of real traffic against always-strongest; click "Generate sample traffic" to fill it), *Live run* (every agent, its model and why), *Models* (the catalog) and *Benchmark* (the full statistics). A button in the header switches between dark and light themes.

## 7. OpenAI-compatible gateway

The router speaks the OpenAI chat API. Any app or library that supports a custom `base_url` gets routing, verification and a cost limit by changing **one line**:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="your-gateway-key")
reply = client.chat.completions.create(
    model="gpt-4o",  # ignored: the router picks the model
    messages=[{"role": "user", "content": "Summarise the main contract risks."}],
    extra_headers={"x-router-risk": "high"},  # optional routing hint
)
print(reply.model)                      # the model that really answered
print(reply.model_extra["router"])      # why it was chosen, cost, escalations, checks
```

A runnable version, including streaming, is in [`examples/openai_client_demo.py`](examples/openai_client_demo.py).

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Routed, verified chat completion (`stream: true` supported) |
| `GET /v1/models` | Lists the virtual `auto` model |

**Routing hints** (optional request headers):

| Header | Values | Effect |
|---|---|---|
| `x-router-risk` | `low`, `medium`, `high` | Sets the quality floor and whether an independent judge is required |
| `x-router-category` | `extraction`, `summarization`, `reasoning`, `coding`, `tool_use` | Chooses which measured profile applies |
| `x-router-sensitive` | `true`, `false` | Restricts the call to models approved for sensitive data |
| `x-router-shadow` | `true`, `false` | Enables shadow mode (below) |

The response includes a `router` block: the model used, the routing mode and reason, total cost including rejected attempts, escalations, which checks passed, whether a judge was used, and any personal-data kinds detected.

### Safety rules

- **Only verified answers are returned.** If nothing can be verified, the client gets `422 router_abstained`, not a 5xx, because OpenAI's SDKs retry 5xx errors automatically and would spend money again for the same refused call.
- **Every request has a hard limit** (default $0.10 and 10 model calls).
- **Live mode is locked by default.** `GATEWAY_MODE=live` refuses to run unless `GATEWAY_API_KEY` is set. Clients send that key as their normal OpenAI API key.
- Errors use OpenAI's error format, so client libraries can parse them.

### Verification order

Checks run cheapest first and stop at the first failure:

1. `non_empty`: the answer must contain text.
2. `json`: valid JSON, when the client sent `response_format: json_object`.
3. `python_syntax`: fenced Python code must parse (it is parsed, never executed).
4. `arithmetic`: for a short prompt like "What is 17 × 23?", the answer's final number must equal the computed value. A match is **conclusive**, so the paid judge is skipped even at high risk. A wrong number is rejected for free.
5. The independent judge, only when risk or missing evidence calls for it and nothing above proved the answer.

### PII guardrail

If a prompt contains personal data (email, phone number, credit card that passes the Luhn checksum, US SSN, Indian Aadhaar or PAN), the sensitive-data rule is forced on: only models approved for sensitive data are eligible, and if there are none the call fails closed. The response lists the *kinds* found, never the values, and prompts are never logged.

### Shadow mode

Add `x-router-shadow: true` to adopt the router with no risk. Your app keeps receiving the strongest model's answer, exactly as before, while the router runs alongside and `router.shadow` reports the model it would have used, whether its answer verified, both costs and `would_save_usd` (negative when the router would have cost more). Each comparison is logged and appears in the Savings tab. In live mode this runs both paths, so spend roughly doubles during the trial.

### Streaming

`stream: true` works. The router verifies the whole answer first, then streams it as standard server-sent events (`stream_options.include_usage` is honoured), so a client never sees an unverified draft. If nothing verifies, the client gets the normal JSON error instead of a broken stream.

### Request history

Every routed call is logged to a local SQLite file (`data/history.sqlite`, not committed) with the model, routing mode, cost, the cost the strongest model would have charged for the same answer, tokens, escalations and whether a judge ran. Prompts and answers are never stored. `GET /history/summary` and `GET /history/recent` serve it, and the Savings tab shows it. Savings include verification and rejected attempts, so the number can be negative.

## 8. Using real models

Real provider entries exist in [`models.json`](backend/app/registry/models.json) but are disabled, because prices must be verified against the provider's current pricing page first. Live mode on the API refuses to run, with a clear `409`, until a real model is enabled and its provider key is set.

The repository includes tooling to measure real models instead of assuming their skill. It works on free tiers: the demo setup uses two Groq models as workers (`groq-gpt-oss-20b` as the cheap one, `groq-gpt-oss-120b` as the stronger one) and a Google AI Studio model as the independent judge (`gemini-3.5-flash-lite`), so the judge comes from a different provider than the workers. Measured results and the reasoning are in [`docs/LIVE_VALIDATION.md`](docs/LIVE_VALIDATION.md).

1. Copy `backend/.env.example` to `backend/.env` and add `GEMINI_API_KEY` and `GROQ_API_KEY`. Keep the file out of version control.
2. **Profile** the workers. This sends the benchmark tasks to the real models, grades each answer against its known result, and writes measured capability profiles. Calls are throttled per provider, spend and call counts are capped, transient errors are retried and never counted as a model failure, and the run resumes if interrupted.

```
cd backend
python -m app.profiling.cli --models groq-gpt-oss-20b groq-gpt-oss-120b --dry-run   # estimate only
python -m app.profiling.cli --models groq-gpt-oss-20b groq-gpt-oss-120b --tasks 100 --yes
```

3. **Trace** the real router and judge on tasks the profiler never saw. For each task it records which model answered, why the router chose it, whether the judge sent the answer back and with what reason, and whether every answer was actually right. The summary reports the judge's measured catch rate and false-reject rate.

```
python -m app.profiling.trace_cli --workers groq-gpt-oss-20b groq-gpt-oss-120b --judge gemini-3.5-flash-lite --yes
```

4. **Compare judges** on identical items, each task with its right answer and a plausible wrong one, to see which judge actually catches mistakes and which wrongly rejects good answers.

```
python -m app.profiling.judge_cli --judges groq-gpt-oss-120b gemini-3.5-flash-lite --yes
```

Outputs go to `data/live_capability_profiles.json`, `data/live_profile_report.json`, `data/live_routing_trace.json` and `data/live_judge_eval.json`. They are kept separate from the simulated profiles, because the two describe different models. To use a dedicated judge in the API, set `JUDGE_MODEL` or pass `judge_model` on a `/run` request; a judge never writes answers, so it cannot grade its own work.

Free tiers cost nothing in practice. The tools report a notional cost at list price so the economics stay visible. Free-tier content may be used by the provider, so never send sensitive data through them.

## 9. Repository layout

```
agent-model-router/
├── backend/
│   ├── app/
│   │   ├── core/          settings, logging, shared enums (tiers, risk, agent roles, task types)
│   │   ├── registry/      model catalog + capability registry (Beta statistics)
│   │   ├── router/        constraints, policy, cascade maths, decision engine
│   │   ├── llm/           provider-agnostic client, simulated models, cost accounting
│   │   ├── verification/  free deterministic checks, judge, cheapest-first pipeline, outcome rules
│   │   ├── guardrails/    PII detection
│   │   ├── workflow/      budget, executor loop, multi-agent runner, traces
│   │   ├── agents/        planner, worker, synthesizer definitions
│   │   ├── gateway/       OpenAI-compatible endpoints, request/response translation, streaming
│   │   ├── history/       SQLite request log and savings summary
│   │   ├── api/           FastAPI routes, schemas, serializers, application factory
│   │   ├── benchmark/     tasks, simulated world, strategies, statistics, CLI
│   │   └── profiling/     live profiling, rate limiting, live routing trace
│   ├── tests/             360+ automated tests
│   └── Dockerfile
├── frontend/              React + TypeScript dashboard (Dockerfile included)
├── examples/              OpenAI SDK demo (routing, streaming, error handling)
├── data/                  benchmark results, simulated and measured capability profiles
├── docs/                  LOGIC.md, TECHNICAL.md, LIVE_VALIDATION.md, images
├── .github/workflows/     CI: backend tests, frontend build, Docker smoke test
└── docker-compose.yml     run dashboard and API with one command
```

## 10. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status, version, configured providers |
| GET | `/models` | Full catalog including disabled models and their prices |
| POST | `/run` | Run the multi-agent workflow and return the complete trace |
| GET | `/benchmark` | The latest saved benchmark results |
| GET | `/history/summary` | Totals, savings against always-strongest, judge-skipped and escalation rates |
| GET | `/history/recent` | The latest logged calls (numbers only, no prompts) |
| POST | `/v1/chat/completions` | OpenAI-compatible routed completion, streaming supported |
| GET | `/v1/models` | OpenAI-compatible model list |

`POST /run` takes the task, a mode (simulated or live), a risk level, a task type, a sensitivity flag, budget limits and an optional dedicated judge, and returns the final answer plus, for every agent call: the model chosen, the routing mode and written reason, every candidate with its measured rate, lower bound and sample size, each attempt with its checks and cost, and the budget used. When a call was handed to a stronger model, `escalation_steps` states why: the check that failed, the judge that said so and its reason, and what the rejected attempt cost.

## 11. Configuration

Settings are read from environment variables or `backend/.env` (never commit this file). See [`backend/.env.example`](backend/.env.example).

| Variable | Meaning |
|---|---|
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | Provider keys; set only the ones you use |
| `JUDGE_MODEL` | Catalog model id for a dedicated judge; empty picks one automatically |
| `CORS_ORIGINS` | Extra allowed browser origins, comma separated, no trailing slash (the deployed dashboard) |
| `GATEWAY_MODE` | `mock` (free, simulated, default) or `live` (real providers, spends money) |
| `GATEWAY_API_KEY` | Key that gateway clients send as their API key; required for live mode |
| `GATEWAY_MAX_COST_USD` | Hard cost limit per gateway request (default 0.10) |
| `GATEWAY_MAX_CALLS` | Hard model-call limit per gateway request (default 10) |
| `ENVIRONMENT`, `LOG_LEVEL` | Runtime environment and log verbosity |

## 12. Honest limitations

- **The headline benchmark is simulated.** Skill tables and judge accuracy there are assumptions. The mechanism is validated; absolute numbers are not predictions for real models. The profiling and trace tools replace those assumptions with measurements for the models you enable, and the measured numbers belong to that run, that task set and that date.
- **Profiles are per task category, not per difficulty,** and they are loaded at start-up: live traffic does not update them yet. A difficulty signal and online learning are the most valuable next refinements.
- **Ground truth is cheap here and expensive in production.** The benchmark has exact answers. A real deployment needs labelled samples or a trusted evaluator to keep profiles fresh and to detect drift.
- **The judge is a model of a judge.** Real judges have correlated blind spots with the models they grade, which is why the router prefers a judge from a different provider and why deterministic checks run first. In the gateway the judge sees only the last message of a conversation, and the arithmetic check covers only short, clearly worded calculations.
- **Gateway scope.** Tool calls are not supported (they return a clear `400`). Streaming sends the answer after it is verified, so the first token is not fast. There is one shared gateway key, no per-client keys or rate limiting. Without a category header, requests are treated as `reasoning`.
- **History is a local SQLite file.** On free hosting with an ephemeral disk it resets on redeploy. It is a log for the dashboard, not a database of record.
- **PII detection is pattern-based.** It catches common formats with strict patterns and will miss names and free-text identifiers. It restricts routing; it does not redact.
- **One seed, one task generator.** Results are repeated across random draws, but the task distribution itself is fixed.
- **Not built yet:** difficulty-aware routing, a semantic cache, per-agent ablation, exhaustive-versus-greedy budget allocation across agents, routing of the verifier role through the capability registry, parallel workers, and human approval for side-effecting tools.

## 13. Further reading

- [`docs/LOGIC.md`](docs/LOGIC.md): how the router thinks: stages, capability maths, the cheap-first calculation, verification and what it does not do.
- [`docs/LIVE_VALIDATION.md`](docs/LIVE_VALIDATION.md): the router on real models: why a cheaper model gets escalated, how judges compare, what verification really costs, where the simulated numbers came from and what to measure instead.
- [`docs/TECHNICAL.md`](docs/TECHNICAL.md): stack, module internals, API contract, configuration, testing, how to extend the system and known limits.