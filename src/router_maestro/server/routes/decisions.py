"""OpenAI Decisions API route."""

from typing import Any

from fastapi import APIRouter, Body, Depends, Response

from router_maestro.providers.base import ProviderError, ProviderFailureKind
from router_maestro.routing.model_ref import ModelRef
from router_maestro.routing.router import Router
from router_maestro.runtime.request_context import get_current_request_context
from router_maestro.server.dependencies import get_app_router

router = APIRouter()

_RESPONSE_HEADERS = frozenset({"content-type", "retry-after"})


@router.post("/api/openai/v1/decisions")
async def create_decision(
    payload: dict[str, Any] = Body(...),
    model_router: Router = Depends(get_app_router),
) -> Response:
    """按 ``provider/model`` 前缀选择 provider，去掉前缀后原样转发请求体。"""
    model = payload.get("model")
    provider_id, _, upstream_model = (
        model.partition("/") if isinstance(model, str) else ("", "", "")
    )
    try:
        ref = ModelRef(provider_id, upstream_model)
    except ValueError as error:
        raise ProviderError(
            "Decisions model must be provider-qualified, "
            "for example 'github-copilot/gpt-6-luna-decisions' or 'openai/gpt-6-luna'",
            status_code=400,
            kind=ProviderFailureKind.CLIENT_REQUEST,
            parameter="model",
        ) from error
    provider = model_router.providers.get(ref.provider)
    if provider is None:
        raise ProviderError(
            f"Provider '{ref.provider}' not found",
            status_code=404,
            kind=ProviderFailureKind.CLIENT_REQUEST,
            parameter="model",
        )
    context = get_current_request_context()
    usage = context.start_usage("openai_decisions", stream=False) if context else None
    if usage is not None:
        usage.attempt(ref, "openai_decisions")
    upstream = await provider.decisions(
        {**payload, "model": ref.upstream_id}, model=ref.upstream_id
    )
    if usage is not None and upstream.is_success and len(upstream.content) <= 256 * 1024:
        # Decisions is byte-preserving. Never require valid JSON to forward the response.
        try:
            body = upstream.json()
        except (ValueError, RecursionError):
            body = None
        if isinstance(body, dict):
            usage.observe_wire(body)
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers={
            name: value
            for name, value in upstream.headers.items()
            if name.lower() in _RESPONSE_HEADERS or name.lower().startswith("x-ratelimit-")
        },
    )
