import { useEffect, useState } from "react";
import { api } from "../api";
import { pct, usd } from "../format";
import type { BenchmarkResults, Health } from "../types";

const LABELS: Record<string, string> = {
  fixed_cheap: "Always cheapest",
  complexity_only: "Complexity rule",
  fixed_strongest: "Always strongest",
  router_cold_start: "Router (no data)",
  router_learned: "Router (learned)",
};

const STEPS = [
  { title: "Filter", text: "Hard rules remove models that are disabled, too small, or not approved for the data." },
  { title: "Choose", text: "Pick the cheapest model whose measured quality lower bound clears the risk floor." },
  { title: "Verify", text: "Check every answer. A failed check escalates to a stronger model or abstains." },
];

export default function Overview({ health }: { health: Health | null }) {
  const [bench, setBench] = useState<BenchmarkResults | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    api.benchmark().then(setBench).catch(() => setFailed(true));
  }, []);

  const cards = bench?.scorecards;
  const router = cards?.router_learned;
  const strongest = cards?.fixed_strongest;
  const cheap = cards?.fixed_cheap;
  const saving =
    router?.cost_per_success_usd != null && strongest?.cost_per_success_usd
      ? 1 - router.cost_per_success_usd / strongest.cost_per_success_usd
      : null;

  const bars = Object.entries(cards ?? {})
    .filter(([, c]) => c.cost_per_success_usd != null)
    .map(([key, c]) => ({ key, label: LABELS[key] ?? key, cost: c.cost_per_success_usd as number }));
  const maxCost = Math.max(...bars.map((b) => b.cost), 1e-9);

  return (
    <div className="stack">
      <section className="hero">
        <h2>The cheapest model that is measured to be good enough</h2>
        <p>
          Agent Model Router sends every LLM call to the lowest-cost model with statistically proven
          quality, verifies the answer, and escalates or refuses instead of guessing.
        </p>
      </section>

      {failed && <div className="panel muted">Benchmark results are not available from the API yet.</div>}

      {router && strongest && cheap && (
        <section className="kpis" aria-label="Headline results">
          <div className="kpi">
            <div className="kpi-value">{saving === null ? "n/a" : pct(saving)}</div>
            <div className="kpi-label">Cheaper per success</div>
            <div className="kpi-note">Router vs always using the strongest model</div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{pct(router.success_rate)}</div>
            <div className="kpi-label">Task success</div>
            <div className="kpi-note">Strongest model: {pct(strongest.success_rate)}</div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{pct(router.false_acceptance_rate)}</div>
            <div className="kpi-label">Wrong answers shipped</div>
            <div className="kpi-note">Cheapest-only: {pct(cheap.false_acceptance_rate)}</div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{router.n.toLocaleString()}</div>
            <div className="kpi-label">Held-out test tasks</div>
            <div className="kpi-note">Simulated models, fixed seed</div>
          </div>
        </section>
      )}

      {bars.length > 0 && (
        <div className="panel">
          <h2>Cost per successful task</h2>
          <p className="muted">Lower is better. The router is highlighted.</p>
          {bars.map((b) => (
            <div className="bar-row" key={b.key}>
              <span>{b.label}</span>
              <div className="bar-track">
                <div
                  className={`bar-fill ${b.key.startsWith("router") ? "router" : ""}`}
                  style={{ width: `${(b.cost / maxCost) * 100}%` }}
                />
              </div>
              <span className="bar-value">{usd(b.cost)}</span>
            </div>
          ))}
        </div>
      )}

      <div className="panel">
        <h2>How every call is decided</h2>
        <div className="steps">
          {STEPS.map((s, i) => (
            <div className="step" key={s.title}>
              <b>{i + 1}</b>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
            </div>
          ))}
        </div>
      </div>

      <div className="panel">
        <h2>System</h2>
        <p className="muted">
          API {health ? `v${health.version}` : "connecting…"} · Providers configured:{" "}
          {health?.configured_providers.length ? health.configured_providers.join(", ") : "none (simulated mode)"} ·
          Judge: {health?.judge_model ?? "automatic"}
        </p>
      </div>
    </div>
  );
}