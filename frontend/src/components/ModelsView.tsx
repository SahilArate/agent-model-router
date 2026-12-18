import type { ModelInfo } from "../types";

export default function ModelsView({ models }: { models: ModelInfo[] }) {
  return (
    <div className="panel">
      <h2>Model catalog</h2>
      <p className="muted">
        Every model the router can choose from. Disabled models are never routed to; live models need
        verified pricing and an API key.
      </p>
      {models.length === 0 ? (
        <p className="muted">No models loaded yet. Is the API awake?</p>
      ) : (
        <table>
          <thead>
            <tr><th>Model</th><th>Provider</th><th>Tier</th><th>Status</th></tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id}>
                <td>{m.id}</td>
                <td>{m.provider}</td>
                <td><span className={`tier tier-${m.tier}`}>{m.tier}</span></td>
                <td><span className={`badge ${m.enabled ? "ok" : "warn"}`}>{m.enabled ? "enabled" : "disabled"}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}