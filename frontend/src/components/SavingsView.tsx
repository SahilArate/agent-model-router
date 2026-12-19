import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { pct, usd } from "../format";
import type { HistoryCall, HistorySummary, RunRequest } from "../types";

const SAMPLE_TASKS = [
  "Summarise the key obligations in a supplier contract.",
  "Debug a function that returns the wrong total.",
  "Plan a database migration with minimal downtime.",
  "Extract the dates and amounts from an invoice.",
  "Compare two pricing plans and recommend one.",
  "Explain the trade-offs of caching API responses.",
];

const sample = (task: string): RunRequest => ({
  task,
  mode: "mock",
  risk: "low",
  category: "reasoning",
  contains_sensitive_data: false,
  max_cost_usd: 0.5,
  max_calls: 20,
  max_steps: 3,
  judge_model: null,
});

export default function SavingsView() {
  const [summary, setSummary] = useState<HistorySummary | null>(null);
  const [recent, setRecent] = useState<HistoryCall[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [s, r] = await Promise.all([api.historySummary(), api.historyRecent(25)]);
      setSummary(s);
      setRecent(r);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not load history.");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const generate = async () => {
    setBusy(true);
    try {
      for (const task of SAMPLE_TASKS) await api.run(sample(task));
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Sample traffic failed.");
    } finally {
      setBusy(false);
    }
  };

  const saved = summary?.savings_usd ?? 0;
  const maxCalls = Math.max(...(summary?.by_model.map((m) => m.calls) ?? [1]), 1);

  return (
    <div className="stack">
      <section className="hero">
        <h2>Savings from real traffic</h2>
        <p>
          Every routed call is logged (numbers only, never prompts) and compared with sending the same
          answer to the strongest model with no verification. Verification costs are included, so this
          number can be negative.
        </p>
        <button className="primary" style={{ width: "auto", padding: "9px 18px" }} onClick={generate} disabled={busy}>
          {busy ? "Running sample requests…" : "Generate sample traffic"}
        </button>
      </section>

      {error && <div className="panel error-text">{error}</div>}

      {summary && (
        <section className="kpis" aria-label="Savings summary">
          <div className="kpi">
            <div className="kpi-value">{`${saved < 0 ? "-" : ""}${usd(Math.abs(saved))}`}</div>
            <div className="kpi-label">Saved vs always-strongest</div>
            <div className="kpi-note">{pct(summary.savings_pct)} of baseline cost</div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{summary.requests}</div>
            <div className="kpi-label">Requests routed</div>
            <div className="kpi-note">{summary.refused} refused (nothing verifiable)</div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{pct(summary.judge_skipped_rate, 0)}</div>
            <div className="kpi-label">Answers with no judge cost</div>
            <div className="kpi-note">Proven models and free checks</div>
          </div>
          <div className="kpi">
            <div className="kpi-value">{pct(summary.escalation_rate, 0)}</div>
            <div className="kpi-label">Escalated to a stronger model</div>
            <div className="kpi-note">Caught by verification</div>
          </div>
        </section>
      )}

      {summary && summary.by_model.length > 0 && (
        <div className="panel">
          <h2>Where calls were sent</h2>
          {summary.by_model.map((m) => (
            <div className="bar-row" key={m.model_id}>
              <span>{m.model_id}</span>
              <div className="bar-track">
                <div className="bar-fill router" style={{ width: `${(m.calls / maxCalls) * 100}%` }} />
              </div>
              <span className="bar-value">{m.calls}</span>
            </div>
          ))}
        </div>
      )}

      <div className="panel">
        <h2>Recent requests</h2>
        {recent.length === 0 ? (
          <p className="muted">Nothing logged yet. Generate sample traffic, or send a request to the API.</p>
        ) : (
          <table>
            <thead>
              <tr><th>Time</th><th>Source</th><th>Model</th><th>Mode</th><th>Cost</th><th>Baseline</th><th>Result</th></tr>
            </thead>
            <tbody>
              {recent.map((c) => (
                <tr key={c.id}>
                  <td>{new Date(c.created_at * 1000).toLocaleTimeString()}</td>
                  <td>{c.source}</td>
                  <td>{c.model_id}</td>
                  <td>{c.routing_mode}</td>
                  <td>{usd(c.cost_usd)}</td>
                  <td>{usd(c.baseline_cost_usd)}</td>
                  <td><span className={`badge ${c.accepted ? "ok" : "bad"}`}>{c.accepted ? "delivered" : "refused"}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}