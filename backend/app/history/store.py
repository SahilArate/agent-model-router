"""A small SQLite log of routed calls. Only numbers and model names are stored, never prompts."""

import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_HISTORY_PATH = Path(__file__).resolve().parents[3] / "data" / "history.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    source TEXT NOT NULL,
    mode TEXT NOT NULL,
    model_id TEXT NOT NULL,
    routing_mode TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    baseline_cost_usd REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    escalations INTEGER NOT NULL,
    judge_used INTEGER NOT NULL
)
"""


@dataclass(frozen=True)
class HistoryEntry:
    source: str  # "gateway" or "run"
    mode: str  # "mock" or "live"
    model_id: str
    routing_mode: str
    accepted: bool
    cost_usd: float  # everything spent: rejected attempts and verification included
    baseline_cost_usd: float  # the same answer from the strongest model, no verification
    input_tokens: int
    output_tokens: int
    escalations: int
    judge_used: bool
    created_at: float = field(default_factory=time.time)


class HistoryStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(_SCHEMA)
            self._db.commit()

    @classmethod
    def open_or_memory(cls, path: Path) -> "HistoryStore":
        """The file store, or an in-memory one if the disk is not writable."""
        try:
            return cls(path)
        except (OSError, sqlite3.Error):
            return cls()

    def record(self, entry: HistoryEntry) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO calls (created_at, source, mode, model_id, routing_mode, accepted,"
                " cost_usd, baseline_cost_usd, input_tokens, output_tokens, escalations,"
                " judge_used)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.created_at, entry.source, entry.mode, entry.model_id,
                    entry.routing_mode, int(entry.accepted), entry.cost_usd,
                    entry.baseline_cost_usd, entry.input_tokens, entry.output_tokens,
                    entry.escalations, int(entry.judge_used),
                ),
            )
            self._db.commit()

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM calls ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{**dict(r), "accepted": bool(r["accepted"]), "judge_used": bool(r["judge_used"])}
                for r in rows]

    def summary(self) -> dict[str, Any]:
        """Savings compare like with like: only answers that were delivered."""
        with self._lock:
            total = self._db.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(cost_usd), 0) spent FROM calls"
            ).fetchone()
            ok = self._db.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(cost_usd), 0) cost,"
                " COALESCE(SUM(baseline_cost_usd), 0) baseline,"
                " COALESCE(SUM(1 - judge_used), 0) no_judge,"
                " COALESCE(SUM(escalations > 0), 0) escalated FROM calls WHERE accepted = 1"
            ).fetchone()
            models = self._db.execute(
                "SELECT model_id, COUNT(*) calls FROM calls WHERE accepted = 1"
                " GROUP BY model_id ORDER BY calls DESC"
            ).fetchall()
        delivered = ok["n"]
        saved = ok["baseline"] - ok["cost"]
        return {
            "requests": total["n"],
            "delivered": delivered,
            "refused": total["n"] - delivered,
            "total_spent_usd": total["spent"],
            "delivered_cost_usd": ok["cost"],
            "baseline_cost_usd": ok["baseline"],
            "savings_usd": saved,
            "savings_pct": saved / ok["baseline"] if ok["baseline"] else 0.0,
            "judge_skipped_rate": ok["no_judge"] / delivered if delivered else 0.0,
            "escalation_rate": ok["escalated"] / delivered if delivered else 0.0,
            "by_model": [dict(m) for m in models],
        }