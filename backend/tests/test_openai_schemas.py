import pytest
from pydantic import ValidationError

from app.api.openai_schemas import (
    AUTO_MODEL,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ErrorBody,
    ErrorResponse,
    ModelList,
    ModelObject,
    RouterInfo,
    Usage,
)


def request(**overrides) -> ChatCompletionRequest:
    body = {"messages": [{"role": "user", "content": "Hello"}]}
    return ChatCompletionRequest.model_validate({**body, **overrides})


def test_minimal_request_uses_defaults():
    parsed = request()
    assert parsed.model == AUTO_MODEL
    assert parsed.stream is False
    assert parsed.requested_max_tokens is None
    assert parsed.unsupported_features() == []


def test_unknown_fields_are_ignored_so_existing_clients_keep_working():
    parsed = request(presence_penalty=0.5, user="abc", logit_bias={"1": 2})
    assert parsed.messages[0].text() == "Hello"


def test_a_request_without_messages_is_rejected():
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"messages": []})


def test_an_unknown_role_is_rejected():
    with pytest.raises(ValidationError):
        request(messages=[{"role": "wizard", "content": "hi"}])


@pytest.mark.parametrize("bad", [0, -5])
def test_max_tokens_must_be_positive(bad):
    with pytest.raises(ValidationError):
        request(max_tokens=bad)


def test_both_names_for_the_output_limit_are_understood():
    assert request(max_tokens=100).requested_max_tokens == 100
    assert request(max_completion_tokens=200).requested_max_tokens == 200
    # The newer name wins when a client sends both.
    assert request(max_tokens=100, max_completion_tokens=200).requested_max_tokens == 200


def test_message_text_handles_string_parts_and_missing_content():
    assert ChatMessage(role="user", content="plain").text() == "plain"
    assert ChatMessage(role="assistant", content=None).text() == ""
    parts = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "first"},
            {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
            {"type": "text", "text": "second"},
        ],
    )
    assert parts.text() == "first\nsecond"


def test_streaming_and_tools_are_reported_as_unsupported():
    assert request(stream=True).unsupported_features() == ["stream"]
    tool = {"type": "function", "function": {"name": "f"}}
    assert request(tools=[tool]).unsupported_features() == ["tools"]
    assert request(stream=True, tools=[tool]).unsupported_features() == ["stream", "tools"]


def test_an_empty_tools_list_is_not_treated_as_tool_use():
    assert request(tools=[]).unsupported_features() == []


def test_response_has_the_exact_shape_openai_clients_expect():
    response = ChatCompletionResponse(
        id="chatcmpl-abc",
        created=1_700_000_000,
        model="groq-gpt-oss-20b",
        choices=[Choice(message=ChatCompletionMessage(content="Hi there"))],
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )
    body = response.model_dump(exclude_none=True)
    assert body["object"] == "chat.completion"
    assert body["choices"][0] == {
        "index": 0,
        "message": {"role": "assistant", "content": "Hi there"},
        "finish_reason": "stop",
    }
    assert body["usage"]["total_tokens"] == 5
    assert "router" not in body


def test_router_block_is_included_when_present():
    info = RouterInfo(
        model_id="mock-small",
        routing_mode="proven",
        cost_usd=0.0001,
        escalations=0,
        reason="cheapest model that clears the floor",
    )
    response = ChatCompletionResponse(
        id="chatcmpl-abc",
        created=1,
        model="mock-small",
        choices=[Choice(message=ChatCompletionMessage(content="ok"))],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        router=info,
    )
    assert response.model_dump()["router"]["routing_mode"] == "proven"


def test_model_list_shape():
    listing = ModelList(data=[ModelObject(id=AUTO_MODEL)])
    assert listing.model_dump() == {
        "object": "list",
        "data": [
            {"id": "auto", "object": "model", "created": 0, "owned_by": "agent-model-router"}
        ],
    }


def test_error_envelope_matches_openais():
    body = ErrorBody(message="Streaming is not supported yet.", param="stream", code="unsupported")
    error = ErrorResponse(error=body)
    assert error.model_dump() == {
        "error": {
            "message": "Streaming is not supported yet.",
            "type": "invalid_request_error",
            "param": "stream",
            "code": "unsupported",
        }
    }