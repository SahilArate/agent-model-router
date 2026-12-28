# How the router thinks

This document explains the decision logic of Agent Model Router: how it picks a model for each
LLM call, how it checks the answer, and when it spends more money. For code layout and APIs, see
[TECHNICAL.md](TECHNICAL.md).

## The problem

A multi-agent app makes many LLM calls: a planner, several workers, a synthesizer. Sending every
call to the strongest model wastes money. Sending every call to the cheapest model risks wrong
answers. The router tries to use the cheapest model that is **measurably good enough**, and to
notice when it was not.

Three ideas make this work:

1. **Hard rules first.** Some models are simply not allowed for a call.
2. **Evidence, not guesses.** A model is only trusted for a kind of task if we have measured it.
3. **Verify and escalate.** Every answer is checked. If it fails, a stronger model tries again.

## One call, step by step

```
RoutingRequest
   |
   v
Stage A  Hard constraints      remove models that break a rule
   |
   v
Stage B  Pick the primary      cheapest model whose measured lower bound clears the floor
   |
   v
Stage C  Escalation path       one stronger model per higher tier, cheapest first
   |
   v
Generate -> Verify -> Accept | Escalate | Abstain
```

### Stage A: hard constraints

A model is removed before any cost or quality reasoning if it breaks any of these rules
(`router/constraints.py`):

- the model is disabled
- its provider is not in the request's allowed providers
- the data is sensitive and the model is not approved for sensitive data
- the context window is too small for input plus maximum output
- tools or structured output are needed and the model does not support them
- the worst-case cost (full output allowance, no cache hits) exceeds the call's budget

The gateway adds one more hard rule before routing: if personal data is detected in the
conversation (email, phone, card, SSN, Aadhaar or PAN), the call is forced to
`contains_sensitive_data`, so only models approved for sensitive data can be considered. The
detector returns kinds only; it does not redact or log the values.

Every rejection keeps its reasons, so the dashboard can show *why* a model was not considered.
If nothing survives, the call is not made and the workflow abstains.

Optimisation never overrides these rules. A cheap model that is not approved for sensitive data
stays out no matter how good it looks.

### Stage B: choose the primary model

Each remaining model gets a **capability estimate** for this exact combination of
*(model, agent role, task category)*. The estimate is described below. A model is **qualified**
when it has enough evidence and its lower bound clears the quality floor for the call's risk
level.

| Situation | Mode | What the router does |
|---|---|---|
| At least one model is qualified | `proven` | Pick the cheapest qualified model |
| None qualified, risk is **low** | `cheap_first` | Start with the cheapest eligible model and rely on verification |
| None qualified, risk is medium or high | `strongest` | Use the strongest eligible model |

If cheap-first is chosen, the router also checks whether it is really cheaper (see
"Does cheap-first pay off?"). If not, it skips straight to the next tier and reports
`direct_upgrade`.

### Stage C: escalation path

The fallback list holds one model per higher tier, in tier order, cheapest within each tier.
The policy caps how many escalations are allowed (default 2).

## Capability profiles

For each *(model, agent, category)* the registry counts successes and failures. The true success
rate is treated as **Beta distributed**:

```
alpha = 1 + successes      beta = 1 + failures      (a flat prior)
mean        = alpha / (alpha + beta)
lower_bound = the 5th percentile of Beta(alpha, beta)
```

The router compares the **lower bound**, not the mean. Thin evidence therefore cannot beat solid
evidence. A model also needs at least 10 samples before it counts as having sufficient evidence.

Examples with a perfect record:

| Record | Mean | Lower bound (5%) |
|---|---|---|
| 0 / 0 | 0.50 | 0.05 |
| 20 / 20 | 0.95 | **0.87** |
| 50 / 50 | 0.98 | **0.94** |

So 20 perfect answers are enough for a low-risk floor of 0.80 but not for the medium floor of
0.90. Fifty perfect answers clear the medium floor but still not the high floor of 0.95. Trust
has to be earned with more data.

Profiles describe **our own task distribution**, not the model in general.

## Risk levels and quality floors

Risk says how costly a wrong answer is. It changes the **process**, not just the model.

| Risk | Default floor | Cheap-first allowed | Independent verifier |
|---|---|---|---|
| low | 0.80 | yes | only if the model was not proven |
| medium | 0.90 | no | always |
| high | 0.95 | no | always |

Floors are configurable in `RoutingPolicy`.

## Does cheap-first pay off?

Trying a cheap model first only saves money if it rarely fails. The router computes this
instead of guessing (`router/cascade.py`):

```
cascade = c_cheap + c_verify + P(escalate) * (c_strong + c_verify)
direct  = c_strong + c_verify
```

`P(escalate)` is `1 - mean` of the cheap model's estimate. The cascade is used only if
`cascade < direct`.

Worked example with `c_cheap = $0.001`, `c_strong = $0.01`, `c_verify = $0.0005`:

| Cheap model failure chance | Cascade cost | Direct cost | Result |
|---|---|---|---|
| 30% | $0.00465 | $0.0105 | cheap-first wins |
| 95% | $0.01148 | $0.0105 | skip the cheap model |

## Verification

Every generated answer goes through a **verification pipeline**
(`verification/`). Checks run cheapest first and stop at the first one that does not pass.

- **Deterministic checks** cost nothing and cannot share a model's blind spots: non-empty,
  schema validation (for example the planner must return valid JSON steps), required phrases,
  regex, length limits, valid JSON, fenced Python syntax, and exact arithmetic for short,
  clearly worded calculations.
- **LLM judge** (optional, costs money): a different model grades the answer against a rubric.

The pipeline stops at the first failure. It also stops at a **conclusive** pass: an exact
arithmetic match proves the answer, so the remaining checks and the paid judge are skipped.
Checks that do not apply pass quietly and leave the decision to the next check.

Each agent call carries two pipelines: a basic one (deterministic only) and a judged one
(deterministic plus judge). The router decides which one to use through the flag
`requires_independent_verifier`. It is true when risk is above low, or when the chosen model was
not proven. So the decision to pay for a judge is made in one place.

The gateway builds the same two pipelines from the last user prompt. It additionally adds a JSON
check when the client asked for JSON output, a Python-syntax check for fenced Python, and an
arithmetic check when the prompt contains one unambiguous expression.

### Judge selection

- A configured judge (`JUDGE_MODEL` or a per-run choice) is used when it is enabled and is not
  the worker.
- Otherwise the cheapest model from a **different provider** is chosen, because different
  providers are more likely to make different mistakes.
- A same-provider judge is allowed but flagged as weaker.
- A worker is never its own judge. A dedicated judge is also removed from the worker pool for
  that run.

### Judges fail closed

If the judge cannot run or answers with something unparseable, the result is `ERROR`, not
`PASS`. An output that could not be verified is never treated as verified.

## After verification: accept, escalate or abstain

(`verification/outcome.py`)

| Verification result | Action |
|---|---|
| All checks pass | **Accept** |
| A check failed and a stronger model remains | **Escalate** with the failure reason added to the prompt |
| A check failed and no stronger model remains | **Abstain** |
| A check could not run (error) | **Abstain**: the output is unverified, not known to be bad, so a more expensive model would not help |

If a provider call itself fails (timeout, API error), the executor moves to the next fallback
model without counting it as a quality failure.

## Budgets and loop safety

Every workflow has a `Budget` with a maximum cost and a maximum number of calls. It is checked
**before every model call**. A single call can overshoot by its own cost, but it cannot loop. The
escalation loop is also bounded: each pass uses up one model from the fallback list.

## The workflow

(`workflow/runner.py`)

1. **Planner** breaks the task into steps (schema-checked JSON).
2. **Worker** runs each step, seeing short summaries of earlier results (each compressed to about
   400 characters so context does not grow at every hop).
3. **Synthesizer** combines the results into the final answer.

Every call goes through the same routed executor. If any agent abstains, the workflow stops
instead of building on an unverified result, and reports where it stopped.

## How profiles are learned

- **Benchmark** (`python -m app.benchmark.cli`): generates tasks with known answers from a seed,
  splits them 40/20/40 into train / validation / test, learns profiles on train, tunes the
  low-risk floor on validation only, then compares five strategies on the held-out test split.
  Results come with Wilson intervals and exact McNemar tests. The models in this benchmark are
  **simulated**, so it tests the machinery, not real model quality.
- **Live profiling** (`python -m app.profiling.cli`): measures real models on the same kinds of
  tasks and writes separate live profiles. Simulated and live profiles are kept apart on purpose,
  so simulated skill numbers can never route real calls.
- **Judge evaluation** (`python -m app.profiling.judge_cli`): tests a judge on its own using
  answers known to be right or wrong, so judges are chosen by measured catch rate.

## What the router does not do

- It does not predict how hard an individual prompt is. Profiles are per category, not per
  difficulty.
- Profiles are loaded from files at start-up; live traffic does not update them yet.
- Capability is measured against the task types we generate. A new kind of task needs new
  evidence.
- A judge can be wrong. That is why deterministic checks run first and why the judge's own
  accuracy is measured separately.
