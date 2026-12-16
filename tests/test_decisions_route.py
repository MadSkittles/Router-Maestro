"""OpenAI Decisions API route contracts."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from router_maestro.auth.storage import ApiKeyCredential
from router_maestro.config.priorities import AuditConfig, PrioritiesConfig
from router_maestro.providers import AnthropicProvider, CopilotProvider
from router_maestro.providers.base import BaseProvider
from router_maestro.providers.http_executor import ProviderHttpClientPool
from router_maestro.providers.openai import OpenAIProvider
from router_maestro.server.app import create_app

ROUTER_KEY = "downstream-router-key"
QUESTIONS = [
    {"type": "predicate", "name": "is_bug", "instructions": "This is a bug report."},
    {
        "type": "choice",
        "name": "team",
        "instructions": "Which team owns this?",
        "choices": [{"value": "mobile"}, {"value": "backend"}],
    },
]
DECISION_RESPONSE = (
    b'{"model":"gpt-6-luna","answers":['
    b'{"type":"predicate","name":"is_bug","probability":0.97},'
    b'{"type":"choice","name":"team","choice":"mobile","confidence":0.9,'
    b'"probabilities":[{"value":"mobile","probability":0.9},'
    b'{"value":"backend","probability":0.1}]}],'
    b'"usage":{"input_tokens":40,"input_tokens_details":{"cached_tokens":0,'
    b'"cache_write_tokens":0},"output_tokens":0,'
    b'"output_tokens_details":{"reasoning_tokens":0},"total_tokens":40}}'
)

Handler = Callable[[httpx.Request], httpx.Response]


def _openai(handler: Handler) -> OpenAIProvider:
    provider = OpenAIProvider(base_url="https://openai.example/v1")
    provider.auth_manager.get_credential = lambda _name: ApiKeyCredential(  # type: ignore[method-assign]
        key="openai-secret"
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider._http_client_pool = ProviderHttpClientPool(lambda: client)
    return provider


def _copilot(handler: Handler) -> CopilotProvider:
    async def noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    provider = CopilotProvider()
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider.ensure_token = noop  # type: ignore[method-assign]
    provider._get_headers = lambda *args, **kwargs: {  # type: ignore[method-assign]
        "Authorization": "Bearer copilot-token",
        "Content-Type": "application/json",
    }
    return provider


@dataclass
class _Snapshot:
    config: PrioritiesConfig
    revision: str = "test"


@dataclass
class _Lease:
    router: object
    config_snapshot: _Snapshot
    generation_id: int = 1

    async def release(self) -> None:
        return None


@dataclass
class _Owner:
    lease: _Lease

    async def acquire(self) -> _Lease:
        return self.lease


async def _post(
    monkeypatch,
    providers: dict[str, BaseProvider],
    body: Any,
    *,
    key: str | None = ROUTER_KEY,
    trace_dir: Path | None = None,
) -> httpx.Response:
    monkeypatch.setenv("ROUTER_MAESTRO_API_KEY", ROUTER_KEY)
    monkeypatch.delenv("ROUTER_MAESTRO_TRACE", raising=False)
    snapshot = _Snapshot(
        PrioritiesConfig(
            audit=AuditConfig(
                enabled=trace_dir is not None,
                trace_dir=str(trace_dir) if trace_dir is not None else None,
            )
        )
    )
    app = create_app()
    app.state.runtime_config_repository = SimpleNamespace(read=lambda: snapshot)
    app.state.router_owner = _Owner(_Lease(SimpleNamespace(providers=providers), snapshot))
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/api/openai/v1/decisions", json=body, headers=headers)
    finally:
        for provider in providers.values():
            await provider.close()


def _recording(requests: list[httpx.Request], response: httpx.Response) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response.request = request
        return response

    return handler


def _ok() -> httpx.Response:
    return httpx.Response(
        200,
        content=DECISION_RESPONSE,
        headers={
            "content-type": "application/json",
            "x-ratelimit-remaining-requests": "99",
            "openai-organization": "org-secret",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "provider_id", "upstream_url", "upstream_auth", "upstream_model"),
    [
        (
            "openai/gpt-6-luna",
            "openai",
            "https://openai.example/v1/decisions",
            "Bearer openai-secret",
            "gpt-6-luna",
        ),
        (
            "github-copilot/gpt-6-luna-decisions",
            "github-copilot",
            "https://api.githubcopilot.com/v1/decisions",
            "Bearer copilot-token",
            "gpt-6-luna-decisions",
        ),
    ],
)
async def test_decisions_routes_by_provider_prefix(
    monkeypatch, model, provider_id, upstream_url, upstream_auth, upstream_model
) -> None:
    requests: list[httpx.Request] = []
    handler = _recording(requests, _ok())
    providers: dict[str, BaseProvider] = {
        "openai": _openai(handler if provider_id == "openai" else _unreachable),
        "github-copilot": _copilot(handler if provider_id == "github-copilot" else _unreachable),
    }
    body = {
        "model": model,
        "input": [{"role": "user", "content": [{"type": "input_json", "data": {"os": "iOS"}}]}],
        "questions": QUESTIONS,
        "prompt_cache_key": "tickets-v1",
    }

    with patch("router_maestro.runtime.request_usage.logger.info") as info:
        response = await _post(monkeypatch, providers, body)
    info.assert_called_once()
    fmt, *args = info.call_args.args
    line = fmt % tuple(args)
    assert f"provider={provider_id} model={upstream_model}" in line
    assert "input_tokens=40 cached_tokens=0 cache_write_tokens=0 output_tokens=0" in line
    assert "e2e_tps=0.00" in line
    assert "tickets-v1" not in line

    assert response.status_code == 200
    assert response.content == DECISION_RESPONSE
    assert response.headers["x-ratelimit-remaining-requests"] == "99"
    assert "openai-organization" not in response.headers
    assert [(request.method, str(request.url)) for request in requests] == [("POST", upstream_url)]
    assert json.loads(requests[0].content) == {**body, "model": upstream_model}
    assert requests[0].headers["authorization"] == upstream_auth
    assert ROUTER_KEY not in repr(dict(requests[0].headers))


def _unreachable(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected upstream call to {request.url}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "status_code"),
    [
        ("gpt-6-luna", 400),
        ("openai/", 400),
        ("openai/   ", 400),
        ("openai//gpt-6-luna", 400),
        ("openai/gpt-6-luna/", 400),
        (" openai/gpt-6-luna", 400),
        (None, 400),
        ("unknown-provider/gpt-6-luna", 404),
        ("anthropic/gpt-6-luna", 501),
    ],
)
async def test_decisions_rejects_unroutable_models_without_upstream_call(
    monkeypatch, model, status_code
) -> None:
    providers: dict[str, BaseProvider] = {
        "openai": _openai(_unreachable),
        "anthropic": AnthropicProvider(),
    }
    body = {"input": "hi", "questions": QUESTIONS}
    if model is not None:
        body["model"] = model

    response = await _post(monkeypatch, providers, body)

    assert response.status_code == status_code
    error = response.json()["error"]
    assert isinstance(error["message"], str) and error["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "wrong-key"])
async def test_decisions_requires_router_maestro_auth(monkeypatch, key) -> None:
    response = await _post(
        monkeypatch,
        {"openai": _openai(_unreachable)},
        {"model": "openai/gpt-6-luna", "input": "hi", "questions": QUESTIONS},
        key=key,
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_decisions_preserves_upstream_error(monkeypatch) -> None:
    error_body = (
        b'{"error":{"message":"Model is not supported for this request.",'
        b'"code":"model_not_supported","param":"model","type":"invalid_request_error"}}'
    )
    requests: list[httpx.Request] = []
    handler = _recording(
        requests,
        httpx.Response(
            400,
            content=error_body,
            headers={"content-type": "application/json", "retry-after": "1"},
        ),
    )

    response = await _post(
        monkeypatch,
        {"github-copilot": _copilot(handler)},
        {"model": "github-copilot/gpt-6-luna", "input": "hi", "questions": QUESTIONS},
    )

    assert response.status_code == 400
    assert response.content == error_body
    assert response.headers["retry-after"] == "1"
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_decisions_copilot_auth_rejection_after_retry_uses_router_error(
    monkeypatch,
) -> None:
    upstream_body = b'{"error":{"message":"not entitled","code":"not_entitled"}}'
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            403,
            content=upstream_body,
            headers={
                "content-type": "application/json",
                "retry-after": "7",
                "x-ratelimit-remaining-requests": "0",
            },
            request=request,
        )

    response = await _post(
        monkeypatch,
        {"github-copilot": _copilot(handler)},
        {"model": "github-copilot/gpt-6-luna-decisions", "input": "hi", "questions": QUESTIONS},
    )

    assert len(requests) == 2
    assert response.status_code == 403
    assert response.content != upstream_body
    assert "not_entitled" not in response.text
    assert "retry-after" not in response.headers
    assert "x-ratelimit-remaining-requests" not in response.headers


@pytest.mark.asyncio
async def test_decisions_copilot_strips_anthropic_beta_on_every_attempt(monkeypatch) -> None:
    observed: list[tuple[str, str | None]] = []
    statuses = iter([401, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append((request.headers["authorization"], request.headers.get("anthropic-beta")))
        status_code = next(statuses)
        if status_code == 200:
            return _recording([], _ok())(request)
        return httpx.Response(status_code, json={"error": "expired"}, request=request)

    async def noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    provider = CopilotProvider()
    provider._cached_token = "copilot-token"
    provider._token_expires = int(time.time()) + 600
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider.ensure_token = noop  # type: ignore[method-assign]
    monkeypatch.setenv("ROUTER_MAESTRO_API_KEY", ROUTER_KEY)
    monkeypatch.delenv("ROUTER_MAESTRO_TRACE", raising=False)
    snapshot = _Snapshot(PrioritiesConfig())
    app = create_app()
    app.state.runtime_config_repository = SimpleNamespace(read=lambda: snapshot)
    app.state.router_owner = _Owner(
        _Lease(SimpleNamespace(providers={"github-copilot": provider}), snapshot)
    )
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/openai/v1/decisions",
                json={
                    "model": "github-copilot/gpt-6-luna-decisions",
                    "input": "hi",
                    "questions": QUESTIONS,
                },
                headers={
                    "Authorization": f"Bearer {ROUTER_KEY}",
                    "anthropic-beta": "context-management-2025-06-27",
                },
            )
    finally:
        await provider.close()

    assert response.status_code == 200
    assert observed == [("Bearer copilot-token", None), ("Bearer copilot-token", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "provider_factory"),
    [("openai/gpt-6-luna", _openai), ("github-copilot/gpt-6-luna-decisions", _copilot)],
)
async def test_decisions_requests_are_traced(
    monkeypatch, tmp_path, model, provider_factory
) -> None:
    provider_id = model.split("/", 1)[0]
    requests: list[httpx.Request] = []

    response = await _post(
        monkeypatch,
        {provider_id: provider_factory(_recording(requests, _ok()))},
        {"model": model, "input": "hi", "questions": QUESTIONS},
        trace_dir=tmp_path,
    )

    assert response.status_code == 200
    trace_dirs = list(tmp_path.iterdir())
    assert len(trace_dirs) == 1
    assert trace_dirs[0].name == response.headers["x-request-id"]
    records = {path.name for path in trace_dirs[0].iterdir()}
    assert records == {"inbound.json", "upstream.json", "upstream_resp.json", "outbound.json"}
    upstream = json.loads((trace_dirs[0] / "upstream.json").read_text(encoding="utf-8"))
    assert upstream["url"] == str(requests[0].url)
    upstream_resp = json.loads((trace_dirs[0] / "upstream_resp.json").read_text(encoding="utf-8"))
    assert upstream_resp["status"] == 200
