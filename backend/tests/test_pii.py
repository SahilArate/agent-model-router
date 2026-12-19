import pytest
from fastapi.testclient import TestClient
from test_gateway_api import make_services

from app.api.factory import create_app
from app.guardrails.pii import detect_pii
from app.registry.catalog import ModelCatalog


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("Contact me at jane.doe@example.com please", ["email"]),
        ("Call +91 98765 43210 tomorrow", ["phone"]),
        ("Card 4111 1111 1111 1111 expires soon", ["credit_card"]),
        ("My SSN is 123-45-6789", ["ssn"]),
        ("Aadhaar 2345 6789 0123", ["aadhaar"]),
        ("PAN number ABCDE1234F", ["pan"]),
        ("Email a@b.co or call 020 7946 0958", ["email", "phone"]),
    ],
)
def test_detects_each_kind_of_personal_data(text, kinds):
    assert detect_pii(text) == kinds


@pytest.mark.parametrize(
    "text",
    [
        "Summarise the contract risks.",
        "What is 17 * 23?",
        "Order 4111 1111 1111 1112 failed",  # fails the card checksum
        "The invoice total is 1,234,567 rupees",
        "Version 3.11.9 was released in 2024",
    ],
)
def test_ordinary_text_is_not_flagged(text):
    assert detect_pii(text) == []


def post(prompt: str):
    client = TestClient(create_app(make_services()))
    body = {"messages": [{"role": "user", "content": prompt}]}
    return client.post("/v1/chat/completions", json=body)


def test_personal_data_in_a_prompt_forces_an_approved_model():
    approved = {m.id for m in ModelCatalog.from_file().all() if m.approved_for_sensitive_data}
    response = post("Draft a reply to jane.doe@example.com about her refund.")

    if response.status_code == 200:
        body = response.json()
        assert body["model"] in approved
        assert body["router"]["pii_detected"] == ["email"]
    else:  # no approved model exists in this catalog, so the call fails closed
        assert not approved
        assert response.json()["error"]["code"] == "router_abstained"


def test_the_detected_values_are_never_echoed_in_the_response():
    response = post("Draft a reply to jane.doe@example.com about her refund.")
    assert "jane.doe" not in response.text


def test_a_prompt_without_personal_data_is_unaffected():
    body = post("Summarise the contract risks.").json()
    assert body["router"]["pii_detected"] == []