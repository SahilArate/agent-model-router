from fastapi.testclient import TestClient
from test_gateway_api import HELLO, make_services

from app.api.factory import create_app
from app.history.store import HistoryEntry, HistoryStore
from app.llm.simulated import SimulatedLLM


def entry(**overrides) -> HistoryEntry:
    values = {
        "source": "gateway", "mode": "mock", "model_id": "mock-small", "routing_mode": "proven",
        "accepted": True, "cost_usd": 1.0, "baseline_cost_usd": 4.0, "input_tokens": 10,
        "output_tokens": 5, "escalations": 0, "judge_used": False,
    }
    return HistoryEntry(**{**values, **overrides})


def client_for(responder=None) -> TestClient:
    return TestClient(create_app(make_services(responder)))


def test_an_empty_store_summarises_to_zeros():
    summary = HistoryStore().summary()
    assert summary["requests"] == 0
    assert summary["savings_usd"] == 0
    assert summary["savings_pct"] == 0.0
    assert summary["by_model"] == []


def test_savings_count_delivered_answers_only():
    store = HistoryStore()
    store.record(entry(cost_usd=1.0, baseline_cost_usd=4.0))
    store.record(entry(accepted=False, cost_usd=2.0, baseline_cost_usd=4.0))

    summary = store.summary()

    assert summary["requests"] == 2
    assert summary["delivered"] == 1
    assert summary["refused"] == 1
    assert summary["total_spent_usd"] == 3.0  # refused calls still cost money
    assert summary["savings_usd"] == 3.0  # but they are not counted as savings
    assert summary["savings_pct"] == 0.75


def test_savings_can_be_negative_when_verification_costs_more():
    store = HistoryStore()
    store.record(entry(cost_usd=5.0, baseline_cost_usd=4.0, judge_used=True))
    assert store.summary()["savings_usd"] == -1.0


def test_rates_and_model_counts():
    store = HistoryStore()
    store.record(entry(model_id="a", judge_used=False))
    store.record(entry(model_id="a", judge_used=True, escalations=1))
    store.record(entry(model_id="b", judge_used=False))
    store.record(entry(model_id="b", judge_used=False))

    summary = store.summary()

    assert summary["judge_skipped_rate"] == 0.75
    assert summary["escalation_rate"] == 0.25
    assert {m["model_id"]: m["calls"] for m in summary["by_model"]} == {"a": 2, "b": 2}


def test_recent_returns_newest_first_and_respects_the_limit():
    store = HistoryStore()
    for name in ("first", "second", "third"):
        store.record(entry(model_id=name))
    assert [r["model_id"] for r in store.recent(2)] == ["third", "second"]


def test_a_gateway_call_is_recorded_without_its_prompt():
    client = client_for()
    client.post("/v1/chat/completions", json=HELLO)

    summary = client.get("/history/summary").json()
    recent = client.get("/history/recent").json()

    assert summary["requests"] == 1
    assert summary["delivered"] == 1
    assert recent[0]["source"] == "gateway"
    assert "Summarise" not in str(recent)  # prompts are never stored


def test_a_workflow_run_is_recorded():
    client = client_for()
    assert client.post("/run", json={"task": "Plan a short trip"}).status_code == 200

    recent = client.get("/history/recent").json()

    assert recent
    assert {r["source"] for r in recent} == {"run"}


def test_a_refused_call_is_logged_but_not_counted_as_a_saving():
    flawed = {"mock-small": 1.0, "mock-mid": 1.0, "mock-frontier": 1.0}
    client = client_for(SimulatedLLM(flawed))
    assert client.post("/v1/chat/completions", json=HELLO).status_code == 422

    summary = client.get("/history/summary").json()

    assert summary["refused"] == 1
    assert summary["delivered"] == 0
    assert summary["savings_usd"] == 0


def test_recent_rejects_a_bad_limit():
    assert client_for().get("/history/recent?limit=0").status_code == 422