"""OpenAI Decisions API proxy contracts."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from router_maestro.auth.storage import ApiKeyCredential
from router_maestro.providers.http_executor import ProviderHttpClientPool
from router_maestro.providers.openai import OpenAIProvider
from router_maestro.providers.registry import default_provider_registry
from router_maestro.server.dependencies import get_app_router
from router_maestro.server.provider_endpoints import build_provider_endpoints

_DECISION_REQUEST = {
    "model": "gpt-6-luna",
    "input": [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "The app crashes when I open settings."},
                {"type": "input_json", "data": {"os": "iOS 19"}},
            ],
        }
    ],
    "questions": [
        {"type": "predicate", "name": "is_bug", "instructions": "This is a bug report."},
        {
            "type": "choice",
            "name": "team",
            "instructions": "Which team owns this?",
            "choices": [{"value": "mobile"}, {"value": "backend"}],
        },
    ],
}
_DECISION_RESPONSE = (
    b'{"model":"gpt-6-luna","answers":['
    b'{"type":"predicate","name":"is_bug","probability":0.97},'
    b'{"type":"choice","name":"team","choice":"mobile","confidence":0.9,'
    b'"probabilities":[{"value":"mobile","probability":0.9},'
    b'{"value":"backend","probability":0.1}]}],'
    b'"usage":{"input_tokens":40,"input_tokens_details":{"cached_tokens":0,'
    b'"cache_write_tokens":0},"output_tokens":0,'
    b'"output_tokens_details":{"reasoning_tokens":0},"total_tokens":40}}'
)


def _provider(upstream_client: httpx.AsyncClient) -> OpenAIProvider:
    provider = OpenAIProvider(base_url="https://openai.example/v1")
    provider.auth_manager.get_credential = lambda _name: ApiKeyCredential(  # type: ignore[method-assign]
        key="upstream-secret"
    )
    provider._http_client_pool = ProviderHttpClientPool(lambda: upstream_client)
    return provider


def _app(provider: OpenAIProvider) -> FastAPI:
    app = FastAPI()
    app.include_router(build_provider_endpoints(default_provider_registry()))
    app.dependency_overrides[get_app_router] = lambda: SimpleNamespace(
        providers={"openai": provider}
    )
    return app


async def _post(monkeypatch, handler, headers: dict[str, str]) -> httpx.Response:
    monkeypatch.setenv("ROUTER_MAESTRO_API_KEY", "downstream-router-key")
    provider = _provider(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    transport = httpx.ASGITransport(app=_app(provider), raise_app_exceptions=False)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/api/openai/v1/decisions", json=_DECISION_REQUEST, headers=headers
            )
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_decisions_route_forwards_body_and_rewrites_auth(monkeypatch) -> None:
    requests: list[httpx.Request] = []
    bodies: list[bytes] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        bodies.append(await request.aread())
        return httpx.Response(
            200,
            content=_DECISION_RESPONSE,
            headers={
                "content-type": "application/json",
                "x-ratelimit-remaining-requests": "99",
                "openai-organization": "org-secret",
            },
            request=request,
        )

    response = await _post(monkeypatch, handler, {"Authorization": "Bearer downstream-router-key"})

    assert response.status_code == 200
    assert response.content == _DECISION_RESPONSE
    assert response.headers["x-ratelimit-remaining-requests"] == "99"
    assert "openai-organization" not in response.headers
    assert [(item.method, str(item.url)) for item in requests] == [
        ("POST", "https://openai.example/v1/decisions")
    ]
    assert json.loads(bodies[0]) == _DECISION_REQUEST
    assert requests[0].headers["authorization"] == "Bearer upstream-secret"
    assert requests[0].headers["content-type"] == "application/json"
    assert "downstream-router-key" not in repr(dict(requests[0].headers))


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong-key"}])
async def test_decisions_route_requires_router_maestro_auth(monkeypatch, headers) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={}, request=request)

    response = await _post(monkeypatch, handler, headers)

    assert response.status_code == 401
    assert calls == 0


@pytest.mark.asyncio
async def test_decisions_route_preserves_upstream_error(monkeypatch) -> None:
    error_body = (
        b'{"error":{"message":"Invalid model","type":"invalid_request_error",'
        b'"param":"model","code":null}}'
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            content=error_body,
            headers={"content-type": "application/json", "retry-after": "1"},
            request=request,
        )

    response = await _post(monkeypatch, handler, {"Authorization": "Bearer downstream-router-key"})

    assert response.status_code == 400
    assert response.content == error_body
    assert response.headers["retry-after"] == "1"
