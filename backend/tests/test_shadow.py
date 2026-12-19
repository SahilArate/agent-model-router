import pytest
from fastapi.testclient import TestClient
from test_gateway_api import HELLO, make_services

from app.api.factory import create_app
from app.gateway.translate import GatewayOptions, options_from_headers

SHADOW = {"x-router-shadow": "true"}


@pytest.fixture
def client():
    return TestClient(create_app(make_services()))


def test_shadow_header_is_parsed_and_defaults_off():
    assert options_from_headers({}).shadow is False
    assert options_from_headers({"X-Router-Shadow": "TRUE"}).shadow is True
    assert GatewayOptions().shadow is False


def test_a_bad_shadow_value_names_the_header(client):
    response = client.post("/v1/chat/completions", json=HELLO, headers={"x-router-shadow": "maybe"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "x-router-shadow"


def test_in_shadow_mode_the_client_still_gets_the_strongest_models_answer(client):
    body = client.post("/v1/chat/completions", json=HELLO, headers=SHADOW).json()

    assert body["model"] == "mock-frontier"  # what the app would have received anyway
    assert body["choices"][0]["message"]["content"]


def test_the_shadow_block_reports_what_the_router_would_have_done(client):
    shadow = client.post("/v1/chat/completions", json=HELLO, headers=SHADOW).json()["router"][
        "shadow"
    ]

    assert shadow["router_model_id"] != ""
    assert shadow["router_verified"] is True
    assert shadow["would_save_usd"] == pytest.approx(
        shadow["incumbent_cost_usd"] - shadow["router_cost_usd"]
    )


def test_normal_requests_have_no_shadow_block(client):
    body = client.post("/v1/chat/completions", json=HELLO).json()
    assert "shadow" not in body["router"]


def test_a_shadow_comparison_is_logged_with_the_incumbents_real_cost(client):
    shadow = client.post("/v1/chat/completions", json=HELLO, headers=SHADOW).json()["router"][
        "shadow"
    ]

    row = client.get("/history/recent").json()[0]

    assert row["source"] == "shadow"
    assert row["baseline_cost_usd"] == pytest.approx(shadow["incumbent_cost_usd"])
    assert row["cost_usd"] == pytest.approx(shadow["router_cost_usd"])