"""OpenAI-compatible request and response shapes for the gateway endpoint.

The gateway lets any app that already speaks the OpenAI chat API use the router by changing
only its base URL. Only the fields the router can honour are modelled. Unknown fields are
accepted and ignored so existing clients keep working. Behaviour the router cannot provide yet
(tool calls) is reported through `unsupported_features` so the endpoint can refuse
it explicitly instead of silently dropping it.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# The model name clients send to say "let the router choose".
AUTO_MODEL = "auto"


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    # A plain string, or a list of content parts such as {"type": "text", "text": "..."}.
    content: str | list[dict[str, Any]] | None = None

    def text(self) -> str:
        """The message as plain text. Non-text parts (images, audio) are skipped."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts = (p.get("text", "") for p in self.content if p.get("type") == "text")
        return "\n".join(part for part in parts if isinstance(part, str))


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = AUTO_MODEL
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    stream_options: dict[str, Any] | None = None

    @property
    def requested_max_tokens(self) -> int | None:
        """The output limit the client asked for, whichever field name it used."""
        return self.max_completion_tokens or self.max_tokens

    @property
    def wants_json(self) -> bool:
        return bool(self.response_format) and self.response_format.get("type") in {
            "json_object",
            "json_schema",
        }

    @property
    def include_usage(self) -> bool:
        return bool(self.stream_options and self.stream_options.get("include_usage"))

    def unsupported_features(self) -> list[str]:
        """Features the client asked for that the gateway cannot honour yet."""
        found = []
        if self.tools:
            found.append("tools")
        return found


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: Literal["stop", "length"] = "stop"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ShadowInfo(BaseModel):
    """What the router WOULD have done. The client received the incumbent's answer instead."""

    router_model_id: str
    router_verified: bool
    router_cost_usd: float
    incumbent_cost_usd: float
    would_save_usd: float  # negative when the router would have cost more


class RouterInfo(BaseModel):
    """Extra, non-standard block that explains the routing. OpenAI clients ignore it."""

    model_id: str
    routing_mode: str
    cost_usd: float
    escalations: int
    reason: str
    verified_by: list[str] = Field(default_factory=list)  # checks that passed
    shadow: ShadowInfo | None = None
    pii_detected: list[str] = Field(default_factory=list)  # kinds only, never values
    judge_used: bool = False  # False means verification cost nothing beyond generation


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    # The model that actually produced the answer, not the "auto" the client sent.
    model: str
    choices: list[Choice]
    usage: Usage
    router: RouterInfo | None = None


class ModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "agent-model-router"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelObject]


class ErrorBody(BaseModel):
    message: str
    type: str = "invalid_request_error"
    param: str | None = None
    code: str | None = None


class ErrorResponse(BaseModel):
    """OpenAI's error envelope, so client libraries can parse our failures."""

    error: ErrorBody


class ChunkDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: ChunkDelta
    finish_reason: Literal["stop", "length"] | None = None


class ChatCompletionChunk(BaseModel):
    """One server-sent event of a streamed completion."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None
    router: RouterInfo | None = None