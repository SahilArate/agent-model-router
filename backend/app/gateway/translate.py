"""Translate between the OpenAI chat format and the router's own call description.

Everything here is a pure function with no I/O, so it is easy to test. The HTTP endpoint that
uses these functions is a separate, thin layer.

Design choices:
- The `model` a client sends is ignored. The router decides. The response's `model` field
  reports the model that really answered, so clients can see what was used.
- Routing hints that OpenAI has no field for travel in request headers: `x-router-risk`,
  `x-router-category` and `x-router-sensitive`.
- A call is only returned to the client once verification accepted it. Otherwise the caller
  gets an explicit error, never an unverified answer.
"""

import re
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace

from app.agents.common import VerifierFactory
from app.api.openai_schemas import (
    AUTO_MODEL,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChunkChoice,
    ChunkDelta,
    ErrorBody,
    ErrorResponse,
    ModelList,
    ModelObject,
    RouterInfo,
    ShadowInfo,
    Usage,
)
from app.core.types import AgentRole, RiskLevel, TaskCategory
from app.guardrails.pii import detect_pii
from app.llm.types import ChatMessage
from app.verification.checks import non_empty
from app.verification.deterministic import checks_for_prompt
from app.verification.pipeline import VerificationPipeline
from app.verification.types import CheckStatus
from app.workflow.spec import CallSpec
from app.workflow.trace import CallTrace

STREAM_PIECES_PER_CHUNK = 3
DEFAULT_MAX_OUTPUT_TOKENS = 1024
MAX_OUTPUT_TOKENS_CAP = 4096
RUBRIC = "The answer must correctly and completely respond to the user's request."

HEADER_RISK = "x-router-risk"
HEADER_CATEGORY = "x-router-category"
HEADER_SENSITIVE = "x-router-sensitive"
HEADER_SHADOW = "x-router-shadow"

# The router's message type has three roles. OpenAI's extra roles are folded into them.
_ROLE_MAP = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "assistant": "assistant",
    "tool": "user",
}
_TRUE = {"1", "true", "yes"}
_FALSE = {"0", "false", "no", ""}


class GatewayInputError(ValueError):
    """The request cannot be turned into a routed call. The message is safe to show clients."""

    def __init__(self, message: str, param: str | None = None) -> None:
        super().__init__(message)
        self.param = param


@dataclass(frozen=True)
class GatewayOptions:
    """Routing hints for one gateway call."""

    category: TaskCategory = TaskCategory.REASONING
    risk: RiskLevel = RiskLevel.LOW
    contains_sensitive_data: bool = False
    shadow: bool = False  # answer from the strongest model; only report what the router would do


def options_from_headers(headers: Mapping[str, str]) -> GatewayOptions:
    """Read the optional x-router-* headers. Missing headers keep the safe defaults."""
    lowered = {key.lower(): value.strip() for key, value in headers.items()}

    def pick(name: str, enum_type):
        raw = lowered.get(name)
        if raw is None or raw == "":
            return None
        try:
            return enum_type(raw.lower())
        except ValueError:
            allowed = ", ".join(member.value for member in enum_type)
            raise GatewayInputError(
                f"Invalid {name} '{raw}'. Use one of: {allowed}.", param=name
            ) from None

    def flag(name: str) -> bool:
        raw = lowered.get(name, "").lower()
        if raw not in _TRUE | _FALSE:
            raise GatewayInputError(f"Invalid {name} '{raw}'. Use true or false.", param=name)
        return raw in _TRUE

    sensitive = flag(HEADER_SENSITIVE)
    shadow = flag(HEADER_SHADOW)

    defaults = GatewayOptions()
    return GatewayOptions(
        category=pick(HEADER_CATEGORY, TaskCategory) or defaults.category,
        risk=pick(HEADER_RISK, RiskLevel) or defaults.risk,
        contains_sensitive_data=sensitive,
        shadow=shadow,
    )


def to_messages(request: ChatCompletionRequest) -> tuple[ChatMessage, ...]:
    """Convert the client's messages. Messages without text are dropped."""
    converted = []
    for message in request.messages:
        text = message.text()
        if not text.strip():
            continue
        if message.role == "tool":
            text = f"Tool result:\n{text}"
        converted.append(ChatMessage(role=_ROLE_MAP[message.role], content=text))
    if not converted:
        raise GatewayInputError("The messages contain no text.", param="messages")
    return tuple(converted)


def pii_kinds(request: ChatCompletionRequest) -> list[str]:
    """The kinds of personal data in the client's messages (never the values)."""
    return detect_pii("\n".join(message.text() for message in request.messages))


def output_limit(request: ChatCompletionRequest) -> int:
    """The output budget for the call: what the client asked for, within the gateway's cap."""
    return min(request.requested_max_tokens or DEFAULT_MAX_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS_CAP)


def to_call_spec(
    request: ChatCompletionRequest, options: GatewayOptions, verifiers: VerifierFactory
) -> CallSpec:
    """Describe the client's request as one routed, verified call."""
    messages = to_messages(request)
    checks = checks_for_prompt(messages[-1].content, wants_json=request.wants_json)
    basic, judged = verifiers.build(checks, RUBRIC)
    return CallSpec(
        agent=AgentRole.WORKER,
        category=options.category,
        risk=options.risk,
        messages=messages,
        pipeline=basic,
        judged_pipeline=judged,
        max_output_tokens=output_limit(request),
        # Personal data in the prompt forces the sensitive-data rule, whatever the client said.
        contains_sensitive_data=options.contains_sensitive_data or bool(pii_kinds(request)),
    )


def to_incumbent_spec(spec: CallSpec) -> CallSpec:
    """The same call with no judge: what an app does today, before adopting a router."""
    return replace(spec, pipeline=VerificationPipeline([non_empty()]), judged_pipeline=None)


def shadow_info(routed: CallTrace, incumbent: CallTrace) -> ShadowInfo:
    """Compare the router's trace with the incumbent's, which is what the client received."""
    return ShadowInfo(
        router_model_id=routed.attempts[-1].model_id if routed.attempts else "none",
        router_verified=routed.accepted,
        router_cost_usd=routed.cost_usd,
        incumbent_cost_usd=incumbent.cost_usd,
        would_save_usd=incumbent.cost_usd - routed.cost_usd,
    )


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def to_response(
    trace: CallTrace,
    *,
    max_output_tokens: int,
    completion_id: str | None = None,
    created: int | None = None,
    pii_detected: list[str] | None = None,
    shadow: ShadowInfo | None = None,
) -> ChatCompletionResponse:
    """Build the OpenAI response for an accepted call.

    `usage` describes the answer the client receives (the final attempt). The full cost,
    including rejected attempts and verification, is reported in the `router` block.
    """
    if not trace.accepted or trace.output is None or not trace.attempts or trace.decision is None:
        raise ValueError("only an accepted call can be turned into a completion")

    final = trace.attempts[-1]
    return ChatCompletionResponse(
        id=completion_id or new_completion_id(),
        created=created if created is not None else int(time.time()),
        model=final.model_id,
        choices=[
            Choice(
                message=ChatCompletionMessage(content=trace.output),
                finish_reason="length" if final.output_tokens >= max_output_tokens else "stop",
            )
        ],
        usage=Usage(
            prompt_tokens=final.input_tokens,
            completion_tokens=final.output_tokens,
            total_tokens=final.input_tokens + final.output_tokens,
        ),
        router=RouterInfo(
            model_id=final.model_id,
            routing_mode=trace.decision.mode.value,
            cost_usd=trace.cost_usd,
            escalations=trace.escalations,
            reason=trace.decision.reason,
            verified_by=[c.name for c in final.checks if c.status is CheckStatus.PASS],
            pii_detected=pii_detected or [],
            shadow=shadow,
            judge_used=any(c.judge_model is not None for c in final.checks),
        ),
    )


def to_error(trace: CallTrace) -> ErrorResponse:
    """The error for a call the router refused to answer, in OpenAI's error format."""
    return ErrorResponse(
        error=ErrorBody(
            message=f"The router could not produce a verified answer: {trace.reason}",
            type="server_error",
            code="router_abstained",
        )
    )


def model_list() -> ModelList:
    """What GET /v1/models returns: the single virtual model that means 'let the router pick'."""
    return ModelList(data=[ModelObject(id=AUTO_MODEL)])


def to_sse(completion: ChatCompletionResponse, *, include_usage: bool = False) -> Iterator[str]:
    """Stream an already verified completion as OpenAI server-sent events.

    The router verifies the whole answer before anything is sent, so streaming never exposes
    an unverified draft. The text is split without losing a character.
    """

    def event(chunk: ChatCompletionChunk) -> str:
        return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

    base = {"id": completion.id, "created": completion.created, "model": completion.model}
    choice = completion.choices[0]

    opening = ChunkDelta(role="assistant", content="")
    yield event(ChatCompletionChunk(**base, choices=[ChunkChoice(delta=opening)]))

    pieces = re.findall(r"\s*\S+|\s+", choice.message.content)
    for start in range(0, len(pieces), STREAM_PIECES_PER_CHUNK):
        text = "".join(pieces[start : start + STREAM_PIECES_PER_CHUNK])
        piece = ChunkChoice(delta=ChunkDelta(content=text))
        yield event(ChatCompletionChunk(**base, choices=[piece]))

    closing = ChunkChoice(delta=ChunkDelta(), finish_reason=choice.finish_reason)
    yield event(ChatCompletionChunk(**base, choices=[closing], router=completion.router))
    if include_usage:
        yield event(ChatCompletionChunk(**base, choices=[], usage=completion.usage))
    yield "data: [DONE]\n\n"