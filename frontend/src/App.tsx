import { useEffect, useState } from "react";
import { api, ApiError } from "./api";
import AgentGraph from "./components/AgentGraph";
import BenchmarkView from "./components/BenchmarkView";
import ModelsView from "./components/ModelsView";
import Overview from "./components/Overview";
import SavingsView from "./components/SavingsView";
import RunForm from "./components/RunForm";
import Summary from "./components/Summary";
import TraceDetail from "./components/TraceDetail";
import type { Health, ModelInfo, RunRequest, RunResponse } from "./types";

type Tab = "overview" | "savings" | "run" | "models" | "benchmark";
type Theme = "dark" | "light";

const THEME_STORAGE_KEY = "theme-preference-v2";

const TABS: { id: Tab; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "savings", label: "Savings" },
  { id: "run", label: "Live run" },
  { id: "models", label: "Models" },
  { id: "benchmark", label: "Benchmark" },
];

function initialTheme(): Theme {
  try {
    return localStorage.getItem(THEME_STORAGE_KEY) === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
}

export default function App() {
  const [tab, setTab] = useState<Tab>("overview");
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [health, setHealth] = useState<Health | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [run, setRun] = useState<RunResponse | null>(null);
  const [selected, setSelected] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Free hosting puts the API to sleep when idle, so keep asking until it answers.
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const check = () => {
      api
        .health()
        .then((result) => !cancelled && setHealth(result))
        .catch(() => {
          if (cancelled) return;
          setHealth(null);
          timer = setTimeout(check, 4000);
        });
    };
    check();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    if (health) api.models().then(setModels).catch(() => setModels([]));
  }, [health]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      /* storage can be unavailable; the theme still applies for this visit */
    }
  }, [theme]);

  const execute = async (request: RunRequest) => {
    setBusy(true);
    setError(null);
    try {
      const result = await api.run(request);
      setRun(result);
      setSelected(0);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="app">
      <header>
        <div>
          <h1>Agent Model Router</h1>
          <p className="muted">Every agent call goes to the cheapest model that is measured to be good enough.</p>
        </div>
        <div className="header-right">
          <nav role="tablist" aria-label="Dashboards">
            {TABS.map((t) => (
              <button key={t.id} role="tab" aria-selected={tab === t.id} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
          </nav>
          <span className={`status ${health ? "ok" : "bad"}`}>
            {health ? `API v${health.version}` : "Connecting to API…"}
          </span>
          <button className="icon-btn" aria-label="Toggle light and dark theme"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
            {theme === "dark" ? "☀" : "☾"}
          </button>
        </div>
      </header>

      {tab === "overview" ? (
        <Overview health={health} />
      ) : tab === "savings" ? (
        <SavingsView />
      ) : tab === "models" ? (
        <ModelsView models={models} />
      ) : tab === "benchmark" ? (
        <BenchmarkView />
      ) : (
        <main className="layout">
          <RunForm busy={busy} models={models} onRun={execute} />
          <div className="stack">
            {!health && (
              <div className="panel muted">
                The API is waking up. Free hosting sleeps when idle, so the first request can take
                up to a minute.
              </div>
            )}
            {error && <div className="panel error-text">{error}</div>}
            {!run && !error && (
              <div className="panel muted">
                Run a workflow to see each agent, the model it was given, and why.
              </div>
            )}
            {run && (
              <>
                <Summary run={run} />
                <div className="panel">
                  <h2>Agents</h2>
                  <p className="muted">Select an agent to see how its model was chosen.</p>
                  <AgentGraph traces={run.traces} selected={selected} onSelect={setSelected} />
                </div>
                {run.traces[selected] && <TraceDetail trace={run.traces[selected]} />}
                {run.final_answer && (
                  <div className="panel">
                    <h2>Final answer</h2>
                    <pre className="output">{run.final_answer}</pre>
                  </div>
                )}
                {run.abstained_at && (
                  <div className="panel error-text">
                    Stopped at {run.abstained_at}: the system abstained rather than guess.
                  </div>
                )}
              </>
            )}
          </div>
        </main>
      )}
    </div>
  );
}