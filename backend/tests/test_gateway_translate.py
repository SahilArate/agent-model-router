import pytest
from routing_helpers import ScriptedLLM, client_for

from app.agents.common import VerifierFactory
from app.api.openai_schemas import AUTO_MODEL, ChatCompletionRequest
from app.core.types import RiskLevel, TaskCategory
from app.gateway.translate import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    MAX_OUTPUT_TOKENS_CAP,
    GatewayInputError,
    GatewayOptions,
    model_list,
    options_from_headers,
    output_limit,
    to_call_spec,
    to_error,
    to_messages,
    to_response,
)
from app.registry.capability import CapabilityRegistry
from app.router.engine import ModelRouter
from app.workflow.budget import Budget
from app.workflow.executor import RoutedExecutor


def chat(*messages, **extra) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate({"messages": list(messages), **extra})


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def verifiers_for(script, models) -> VerifierFactory:
    return VerifierFactory(client=client_for(script), judge_candidates=tuple(models))


async def run_through_router(request, script, models, options=None):
    spec = to_call_spec(request, options or GatewayOptions(), verifiers_for(script, models))
    executor = RoutedExecutor(ModelRouter(models, CapabilityRegistry()), client_for(script))
    return spec, await executor.run(spec, Budget(max_cost_usd=100.0))


# ---- headers -------------------------------------------------------------------------------


def test_no_headers_means_safe_defaults():
    assert options_from_headers({}) == GatewayOptions()
    assert GatewayOptions().risk is RiskLevel.LOW


def test_headers_set_risk_category_and_sensitivity_case_insensitively():
    options = options_from_headers(
        {"X-Router-Risk": "HIGH", "x-router-category": "coding", "X-ROUTER-SENSITIVE": "True"}
    )
    assert options == GatewayOptions(TaskCategory.CODING, RiskLevel.HIGH, True)


@pytest.mark.parametrize(
    ("header", "value"),
    [
        ("x-router-risk", "extreme"),
        ("x-router-category", "poetry"),
        ("x-router-sensitive", "maybe"),
    ],
)
def test_invalid_header_values_are_rejected_with_the_header_name(header, value):
    with pytest.raises(GatewayInputError) as caught:
        options_from_headers({header: value})
    assert caught.value.param == header
    assert header in str(caught.value)


# ---- messages ------------------------------------------------------------------------------


def test_roles_are_folded_into_the_routers_three_roles():
    request = chat(
        {"role": "developer", "content": "be brief"},
        user("hi"),
        {"role": "assistant", "content": "hello"},
        {"role": "tool", "content": "42"},
    )
    messages = to_messages(request)
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1].content == "Tool result:\n42"


def test_messages_without_text_are_dropped():
    request = chat(
        {"role": "user", "content": "   "},
        {"role": "assistant", "content": None},
        user("real question"),
    )
    assert [m.content for m in to_messages(request)] == ["real question"]


def test_a_request_with_no_text_at_all_is_rejected():
    with pytest.raises(GatewayInputError) as caught:
        to_messages(chat({"role": "user", "content": ""}))
    assert caught.value.param == "messages"


# ---- output limit and call spec --------------------------------------------------------------


def test_output_limit_default_requested_and_capped():
    assert output_limit(chat(user("x"))) == DEFAULT_MAX_OUTPUT_TOKENS
    assert output_limit(chat(user("x"), max_tokens=300)) == 300
    assert output_limit(chat(user("x"), max_completion_tokens=50_000)) == MAX_OUTPUT_TOKENS_CAP


def test_call_spec_carries_the_options_and_both_pipelines(tier_models, script):
    options = GatewayOptions(TaskCategory.CODING, RiskLevel.MEDIUM, True)
    spec = to_call_spec(chat(user("write a function")), options, verifiers_for(script, tier_models))

    assert spec.category is TaskCategory.CODING
    assert spec.risk is RiskLevel.MEDIUM
    assert spec.contains_sensitive_data is True
    assert spec.task_prompt == "write a function"
    assert spec.judged_pipeline is not None


# ---- end to end through the real router ------------------------------------------------------


async def test_accepted_call_becomes_an_openai_completion(tier_models, script):
    request = chat(user("What is 2+2?"), model="gpt-4o")
    spec, trace = await run_through_router(request, script, tier_models)

    response = to_response(trace, max_output_tokens=spec.max_output_tokens)

    assert response.id.startswith("chatcmpl-")
    assert response.object == "chat.completion"
    # The client asked for "gpt-4o"; the response reports what really answered.
    assert response.model == "small"
    # A plain client request names no agent, so the scripted mock gives its default reply.
    assert response.choices[0].message.content == "ok"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.total_tokens == (
        response.usage.prompt_tokens + response.usage.completion_tokens
    )
    assert response.router is not None
    assert response.router.model_id == "small"
    assert response.router.escalations == 0
    assert response.router.cost_usd == pytest.approx(trace.cost_usd)


async def test_escalated_call_reports_the_model_that_answered_and_the_total_cost(tier_models):
    script = ScriptedLLM({("unknown", "small"): "   "})
    spec, trace = await run_through_router(chat(user("hard question")), script, tier_models)

    response = to_response(trace, max_output_tokens=spec.max_output_tokens)

    assert response.model == "mid"
    assert response.router.escalations == 1
    # Usage is the delivered answer. Cost covers the rejected attempt too.
    assert response.usage.prompt_tokens == trace.attempts[-1].input_tokens
    assert response.router.cost_usd == pytest.approx(trace.cost_usd)
    assert trace.cost_usd > trace.attempts[-1].cost_usd


async def test_hitting_the_output_limit_is_reported_as_length(tier_models, script):
    spec, trace = await run_through_router(chat(user("x"), max_tokens=1), script, tier_models)
    response = to_response(trace, max_output_tokens=spec.max_output_tokens)
    assert response.choices[0].finish_reason == "length"


async def test_abstained_call_cannot_become_a_completion_and_maps_to_an_error(tier_models):
    script = ScriptedLLM(
        {("unknown", "small"): " ", ("unknown", "mid"): " ", ("unknown", "frontier"): " "}
    )
    spec, trace = await run_through_router(chat(user("anything")), script, tier_models)

    assert not trace.accepted
    with pytest.raises(ValueError):
        to_response(trace, max_output_tokens=spec.max_output_tokens)

    error = to_error(trace)
    assert error.error.code == "router_abstained"
    assert error.error.type == "server_error"
    assert trace.reason in error.error.message


def test_model_list_offers_only_the_auto_model():
    assert [m.id for m in model_list().data] == [AUTO_MODEL]