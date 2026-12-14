"""OpenAI-owned Decisions API extension."""

from fastapi import Request, Response

from router_maestro.providers.base import BaseProvider, ProviderError, ProviderFailureKind
from router_maestro.providers.endpoints import ProviderEndpoint
from router_maestro.providers.openai import OpenAIProvider

_RESPONSE_HEADERS = frozenset({"content-type", "retry-after"})


async def proxy_decisions(provider: BaseProvider, request: Request) -> Response:
    if not isinstance(provider, OpenAIProvider):
        raise ProviderError(
            "OpenAI Decisions provider is unavailable",
            status_code=503,
            kind=ProviderFailureKind.UNKNOWN,
            provider=provider.name,
        )
    upstream = await provider.decisions_request(
        downstream_headers=request.headers,
        content=request.stream(),
    )
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers={
            name: value
            for name, value in upstream.headers.items()
            if name.lower() in _RESPONSE_HEADERS or name.lower().startswith("x-ratelimit-")
        },
    )


OPENAI_ENDPOINTS = (
    ProviderEndpoint(
        name="decisions",
        path="/api/openai/v1/decisions",
        methods=frozenset({"POST"}),
        handler=proxy_decisions,
    ),
)
