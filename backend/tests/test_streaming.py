import json

from fastapi.testclient import TestClient
from routing_helpers import ScriptedLLM
from test_gateway_api import HELLO, make_services

from app.api.factory import create_app
from app.api.openai_schemas import ChatCompletionMessage, ChatCompletionResponse, Choice, Usage
from app.gateway.translate import to_sse
from app.llm.simulated import SimulatedLLM

TEXT = "Forty-two is the answer to everything."
STREAM = {**HELLO, "stream": True}


def make_client(responder) -> TestClient:
    return TestClient(create_app(make_services(responder)))


def events(response) -> list[str]:
    return [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]


def streamed_text(chunks) -> str:
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])


def scripted():
    return ScriptedLLM({("unknown", "mock-small"): TEXT})


def test_a_stream_is_sse_chunks_ending_with_done():
    response = make_client(scripted()).post("/v1/chat/completions", json=STREAM)
    data = events(response)
    chunks = [json.loads(d) for d in data[:-1]]

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert data[-1] == "[DONE]"
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert streamed_text(chunks) == TEXT


def test_the_last_content_chunk_carries_the_finish_reason_and_routing_facts():
    response = make_client(scripted()).post("/v1/chat/completions", json=STREAM)
    last = json.loads(events(response)[-2])

    assert last["choices"][0]["finish_reason"] == "stop"
    assert last["router"]["model_id"] == "mock-small"
    assert response.headers["x-router-model"] == "mock-small"


def test_usage_is_sent_only_when_asked_for():
    client = make_client(scripted())
    plain = events(client.post("/v1/chat/completions", json=STREAM))
    asked = events(
        client.post(
            "/v1/chat/completions", json={**STREAM, "stream_options": {"include_usage": True}}
        )
    )

    assert "usage" not in "".join(plain)
    final = json.loads(asked[-2])
    assert final["choices"] == []
    assert final["usage"]["total_tokens"] > 0


def test_a_refused_stream_is_a_normal_json_error_not_a_broken_stream():
    flawed = {"mock-small": 1.0, "mock-mid": 1.0, "mock-frontier": 1.0}
    response = make_client(SimulatedLLM(flawed)).post("/v1/chat/completions", json=STREAM)

    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["code"] == "router_abstained"


def test_splitting_never_loses_or_changes_a_character():
    text = "  Line one\n\nLine  two\twith   odd spacing \n"
    completion = ChatCompletionResponse(
        id="chatcmpl-x",
        created=1,
        model="m",
        choices=[Choice(message=ChatCompletionMessage(content=text))],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    data = [
        line[6:] for line in "".join(to_sse(completion)).splitlines() if line.startswith("data: ")
    ]
    chunks = [json.loads(d) for d in data[:-1]]

    assert streamed_text(chunks) == text