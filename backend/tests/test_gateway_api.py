import pytest
from fastapi.testclient import TestClient
from routing_helpers import ScriptedLLM

from app.api.factory import create_app
from app.api.services import Services
from app.core.config import Settings
from app.llm.backends import MockBackend
from app.llm.client import LLMClient
from app.llm.simulated import SimulatedLLM
from app.registry.capability import CapabilityRegistry
from app.registry.catalog import ModelCatalog

HELLO = {"messages": [{"role": "user", "content": "Summarise the contract risks."}]}


def make_services(responder=None, **settings) -> Services:
    return Services(
        catalog=ModelCatalog.from_file(),
        registry=CapabilityRegistry(),
        settings=Settings(_env_file=None, **settings),
        mock_client=LLMClient(MockBackend(responder=responder or SimulatedLLM({}))),
        live_client=LLMClient(MockBackend()),
    )


def make_client(responder=None, **settings) -> TestClient:
    return TestClient(create_app(make_services(responder, **settings)))


@pytest.fixture
def client():
    return make_client()


def assert_openai_error(response, status, code, param=None):
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["param"] == param
    assert error["message"]
    return error


# ---- the happy path ---------------------------------------------------------------------------


def test_models_lists_the_virtual_auto_model(client):
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["auto"]


def test_chat_completion_has_the_shape_openai_clients_expect(client):
    response = client.post("/v1/chat/completions", json=HELLO)

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"]
    assert body["choices"][0]["finish_reason"] in {"stop", "length"}
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_the_response_says_which_model_really_answered_and_why(client):
    body = client.post("/v1/chat/completions", json={**HELLO, "model": "gpt-4o"}).json()

    # The client asked for gpt-4o. The router chose the cheapest model it could trust.
    assert body["model"] == "mock-small"
    assert body["router"]["model_id"] == "mock-small"
    assert body["router"]["routing_mode"] == "cheap_first"
    assert body["router"]["cost_usd"] > 0


def test_routing_facts_are_also_in_response_headers(client):
    response = client.post("/v1/chat/completions", json=HELLO)

    assert response.headers["x-router-model"] == "mock-small"
    assert response.headers["x-router-mode"] == "cheap_first"
    assert float(response.headers["x-router-cost-usd"]) > 0


def test_a_high_risk_header_sends_the_call_to_the_strongest_model(client):
    response = client.post("/v1/chat/completions", json=HELLO, headers={"x-router-risk": "high"})

    assert response.status_code == 200
    assert response.json()["model"] == "mock-frontier"
    assert response.json()["router"]["routing_mode"] == "strongest"


def test_a_weak_answer_is_verified_and_escalated_before_the_client_sees_it():
    # The cheapest model always returns an empty answer. The client must never receive it.
    client = make_client(SimulatedLLM({"mock-small": 1.0}))

    body = client.post("/v1/chat/completions", json=HELLO).json()

    assert body["choices"][0]["message"]["content"].strip()
    assert body["model"] != "mock-small"
    assert body["router"]["escalations"] >= 1


# ---- refusals and errors -----------------------------------------------------------------------


def test_when_nothing_can_be_verified_the_client_gets_a_422_not_a_bad_answer():
    flawed = {"mock-small": 1.0, "mock-mid": 1.0, "mock-frontier": 1.0}
    client = make_client(SimulatedLLM(flawed))

    response = client.post("/v1/chat/completions", json=HELLO)

    # 422, not 5xx: OpenAI's SDKs retry 5xx errors, which would spend money again.
    error = assert_openai_error(response, 422, "router_abstained")
    assert error["type"] == "server_error"


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"stream": True}, "stream"),
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
    ],
)
def test_features_the_gateway_cannot_honour_are_refused_clearly(client, extra, param):
    response = client.post("/v1/chat/completions", json={**HELLO, **extra})
    assert_openai_error(response, 400, "unsupported_parameter", param)


def test_a_malformed_request_gets_an_openai_style_error(client):
    response = client.post("/v1/chat/completions", json={"model": "auto"})
    assert_openai_error(response, 400, "invalid_request", "messages")


def test_a_body_that_is_not_json_gets_an_openai_style_error(client):
    response = client.post(
        "/v1/chat/completions", content="not json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_a_bad_routing_header_names_the_header(client):
    response = client.post("/v1/chat/completions", json=HELLO, headers={"x-router-risk": "extreme"})
    assert_openai_error(response, 400, "invalid_request", "x-router-risk")


def test_messages_with_no_text_are_rejected(client):
    body = {"messages": [{"role": "user", "content": "   "}]}
    response = client.post("/v1/chat/completions", json=body)
    assert_openai_error(response, 400, "invalid_request", "messages")


def test_other_endpoints_keep_fastapis_own_validation_format(client):
    response = client.post("/run", json={})

    assert response.status_code == 422
    assert "detail" in response.json()
    assert "error" not in response.json()


# ---- access control -----------------------------------------------------------------------------


def test_with_a_gateway_key_set_requests_must_present_it():
    client = make_client(gateway_api_key="s3cret")

    missing = client.post("/v1/chat/completions", json=HELLO)
    wrong = client.post("/v1/chat/completions", json=HELLO, headers={"authorization": "Bearer no"})
    right = client.post(
        "/v1/chat/completions", json=HELLO, headers={"authorization": "Bearer s3cret"}
    )

    assert_openai_error(missing, 401, "invalid_api_key")
    assert_openai_error(wrong, 401, "invalid_api_key")
    assert right.status_code == 200


def test_the_models_list_is_protected_too_but_health_stays_open():
    client = make_client(gateway_api_key="s3cret")

    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_live_mode_refuses_to_run_without_a_gateway_key():
    client = make_client(gateway_mode="live")

    response = client.post("/v1/chat/completions", json=HELLO)

    error = assert_openai_error(response, 503, "gateway_key_required")
    assert "GATEWAY_API_KEY" in error["message"]


def test_live_mode_with_a_key_but_no_usable_models_reports_unavailable():
    client = make_client(gateway_mode="live", gateway_api_key="s3cret")

    response = client.post(
        "/v1/chat/completions", json=HELLO, headers={"authorization": "Bearer s3cret"}
    )

    assert_openai_error(response, 503, "gateway_unavailable")


def test_the_cost_limit_stops_escalation_instead_of_letting_a_request_loop():
    # The first call is always allowed. Here it fails verification, and the budget is already
    # spent, so the router refuses to pay for another attempt.
    client = make_client(SimulatedLLM({"mock-small": 1.0}), gateway_max_cost_usd=1e-12)

    response = client.post("/v1/chat/completions", json=HELLO)

    assert_openai_error(response, 422, "router_abstained")


def test_scripted_responses_flow_through_unchanged():
    llm = ScriptedLLM({("unknown", "mock-small"): "Forty-two."})
    client = make_client(llm)

    body = client.post("/v1/chat/completions", json=HELLO).json()

    assert body["choices"][0]["message"]["content"] == "Forty-two."