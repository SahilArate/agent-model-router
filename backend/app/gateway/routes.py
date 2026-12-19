"""OpenAI-compatible endpoints: POST /v1/chat/completions and GET /v1/models.

Point any OpenAI client at this server (base_url="http://localhost:8000/v1") and its calls are
routed to the cheapest model that is measurably good enough, then verified before they are
returned. See `translate.py` for how requests and responses are converted.

Safety rules:
- Failures use OpenAI's error format, so client libraries can parse them.
- An answer is only returned after verification accepted it. Otherwise the client gets a 422.
  It is deliberately not a 5xx: OpenAI's SDKs retry 5xx errors automatically, and retrying a
  refused call would spend money again for the same result.
- Every request has a hard cost and call limit.
- Live mode (real money) refuses to run unless GATEWAY_API_KEY is set.
"""

import asyncio
import secrets

from fastapi import APIRouter, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.openai_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorBody,
    ErrorResponse,
    ModelList,
)
from app.api.routes import ServicesDep
from app.api.services import InvalidJudgeError, Mode, NoModelsError, Services
from app.gateway.translate import (
    GatewayInputError,
    model_list,
    options_from_headers,
    pii_kinds,
    shadow_info,
    to_call_spec,
    to_error,
    to_incumbent_spec,
    to_response,
    to_sse,
)
from app.workflow.budget import Budget

gateway_router = APIRouter(prefix="/v1", tags=["OpenAI-compatible gateway"])


def error_response(
    status: int,
    message: str,
    *,
    code: str,
    param: str | None = None,
    error_type: str = "invalid_request_error",
) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(message=message, type=error_type, param=param, code=code))
    return JSONResponse(status_code=status, content=body.model_dump())


def authorize(request: Request, services: Services) -> JSONResponse | None:
    """None when the request may proceed, otherwise the error to return."""
    settings = services.settings
    key = settings.gateway_api_key

    if key is None:
        if settings.gateway_mode == "live":
            return error_response(
                503,
                "Live mode spends real money, so the gateway needs GATEWAY_API_KEY to be set.",
                code="gateway_key_required",
                error_type="server_error",
            )
        return None

    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    expected = key.get_secret_value().encode()
    if scheme.lower() != "bearer" or not secrets.compare_digest(token.strip().encode(), expected):
        return error_response(401, "Incorrect API key provided.", code="invalid_api_key")
    return None


async def validation_error_handler(request: Request, exc: RequestValidationError) -> Response:
    """Use OpenAI's error format under /v1; leave every other endpoint's format unchanged."""
    if not request.url.path.startswith("/v1/"):
        return await request_validation_exception_handler(request, exc)

    first = exc.errors()[0]
    param = ".".join(str(part) for part in first["loc"] if part != "body") or None
    message = f"{param}: {first['msg']}" if param else str(first["msg"])
    return error_response(400, message, code="invalid_request", param=param)


@gateway_router.get("/models", response_model=ModelList)
def list_models(request: Request, services: ServicesDep):
    denied = authorize(request, services)
    if denied is not None:
        return denied
    return model_list()


@gateway_router.post(
    "/chat/completions",
    response_model=ChatCompletionResponse,
    response_model_exclude_none=True,
)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    response: Response,
    services: ServicesDep,
):
    denied = authorize(request, services)
    if denied is not None:
        return denied

    unsupported = body.unsupported_features()
    if unsupported:
        name = unsupported[0]
        return error_response(
            400,
            f"'{name}' is not supported by this gateway yet.",
            code="unsupported_parameter",
            param=name,
        )

    try:
        options = options_from_headers(request.headers)
        plan = services.plan_call(Mode(services.settings.gateway_mode))
        spec = to_call_spec(body, options, plan.verifiers)
    except GatewayInputError as exc:
        return error_response(400, str(exc), code="invalid_request", param=exc.param)
    except (NoModelsError, InvalidJudgeError) as exc:
        return error_response(
            503, str(exc), code="gateway_unavailable", error_type="server_error"
        )

    mode = Mode(services.settings.gateway_mode)
    budget = Budget(
        max_cost_usd=services.settings.gateway_max_cost_usd,
        max_calls=services.settings.gateway_max_calls,
    )
    shadow = None
    if options.shadow:
        incumbent = services.plan_incumbent(mode)
        if incumbent is None:
            return error_response(
                503, "No model is available for shadow mode.", code="gateway_unavailable",
                error_type="server_error",
            )
        twin = Budget(max_cost_usd=budget.max_cost_usd, max_calls=budget.max_calls)
        routed, trace = await asyncio.gather(
            plan.executor.run(spec, budget), incumbent.run(to_incumbent_spec(spec), twin)
        )
        if trace.accepted:
            shadow = shadow_info(routed, trace)
            services.record_call(
                routed, "shadow", mode, baseline_cost_usd=trace.cost_usd
            )
    else:
        trace = await plan.executor.run(spec, budget)
        services.record_call(trace, "gateway", mode)
    if not trace.accepted:
        return JSONResponse(status_code=422, content=to_error(trace).model_dump())

    completion = to_response(
        trace,
        max_output_tokens=spec.max_output_tokens,
        pii_detected=pii_kinds(body),
        shadow=shadow,
    )
    # The same facts as the `router` block, readable without parsing the body.
    response.headers["x-router-model"] = completion.model
    response.headers["x-router-mode"] = completion.router.routing_mode
    response.headers["x-router-cost-usd"] = f"{completion.router.cost_usd:.6f}"
    if body.stream:
        return StreamingResponse(
            to_sse(completion, include_usage=body.include_usage),
            media_type="text/event-stream",
            headers={k: v for k, v in response.headers.items() if k.startswith("x-router-")},
        )
    return completion