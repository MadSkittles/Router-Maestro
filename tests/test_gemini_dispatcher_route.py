from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from router_maestro.config import FallbackConfig, FallbackStrategy, PrioritiesConfig
from router_maestro.protocols import WireProtocol
from router_maestro.providers.base import (
    BaseProvider,
    ChatRequest,
    ChatResponse,
    ChatStreamChunk,
    ModelInfo,
    ResponsesRequest,
    ResponsesResponse,
    ResponsesStreamChunk,
)
from router_maestro.providers.bindings import COPILOT_OPENAI_CHAT_BINDING, legacy_endpoint_binding
from router_maestro.providers.copilot import CopilotProvider
from router_maestro.routing.capabilities import Operation, ProviderCapabilities
from router_maestro.routing.router import CACHE_TTL_SECONDS, Router
from router_maestro.runtime.reasoning_capsule import (
    ReasoningCapsuleCodec,
    ReasoningCapsulePayload,
    serialize_opaque_state,
)
from router_maestro.server.generation_pipeline import build_generation_pipeline
from router_maestro.server.routes.gemini import router as gemini_router
from router_maestro.utils.cache import TTLCache

_CAPSULE_KEY = bytes([61]) * 32
_RAW_REASONING_ITEM = {
    "type": "reasoning",
    "id": "rs_gemini_replay",
    "summary": [{"type": "summary_text", "text": "private summary"}],
    "encrypted_content": "opaque-responses-state",
    "status": "completed",
    "future_field": {"must": ["survive", 2]},
}


class _ResponsesOnlyProvider(BaseProvider):
    name = "github-copilot"

    def __init__(self, *, first_reasoning_item: dict | None = None) -> None:
        self.requests: list[ResponsesRequest] = []
        self.first_reasoning_item = first_reasoning_item

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            operations=frozenset({Operation.RESPONSES, Operation.RESPONSES_STREAM})
        )

    def bindings(self):
        return (
            legacy_endpoint_binding(
                binding_id="copilot-openai-responses",
                protocol=WireProtocol.OPENAI_RESPONSES,
                operations=frozenset({Operation.RESPONSES, Operation.RESPONSES_STREAM}),
            ),
        )

    async def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                id="gpt-responses",
                name="gpt-responses",
                provider=self.name,
                supported_endpoints=("/responses",),
            )
        ]

    def is_authenticated(self) -> bool:
        return True

    async def chat_completion(self, request: ChatRequest) -> ChatResponse:
        raise AssertionError(f"Chat transport must not be selected: {request.model}")

    async def chat_completion_stream(
        self,
        request: ChatRequest,
    ) -> AsyncIterator[ChatStreamChunk]:
        raise AssertionError(f"Chat transport must not be selected: {request.model}")
        if False:
            yield ChatStreamChunk(content="")

    async def responses_completion(self, request: ResponsesRequest) -> ResponsesResponse:
        self.requests.append(request)
        return ResponsesResponse(
            content="hello from responses",
            model=request.model,
            usage={"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
            finish_reason="stop",
            reasoning_item=(
                deepcopy(self.first_reasoning_item)
                if len(self.requests) == 1 and self.first_reasoning_item is not None
                else None
            ),
        )

    async def responses_completion_stream(
        self,
        request: ResponsesRequest,
    ) -> AsyncIterator[ResponsesStreamChunk]:
        self.requests.append(request)
        if len(self.requests) == 1 and self.first_reasoning_item is not None:
            summary = "".join(part["text"] for part in self.first_reasoning_item["summary"])
            if summary:
                yield ResponsesStreamChunk(content="", thinking=summary)
            yield ResponsesStreamChunk(
                content="",
                reasoning_item=deepcopy(self.first_reasoning_item),
                output_item_type="reasoning",
                output_item_done=True,
            )
        yield ResponsesStreamChunk(content="hello")
        yield ResponsesStreamChunk(
            content="",
            usage={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
            finish_reason="stop",
        )


class _LegacyChatToolProvider(BaseProvider):
    """Legacy Chat provider whose stream sends each tool call without an index."""

    name = "legacy-chat"

    def __init__(self, *, call_count: int) -> None:
        self.call_count = call_count

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(operations=frozenset({Operation.CHAT, Operation.CHAT_STREAM}))

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="chat-model", name="chat-model", provider=self.name)]

    def is_authenticated(self) -> bool:
        return True

    async def chat_completion(self, request: ChatRequest) -> ChatResponse:
        raise AssertionError(f"stream transport expected: {request.model}")

    async def chat_completion_stream(
        self,
        request: ChatRequest,
    ) -> AsyncIterator[ChatStreamChunk]:
        for index in range(self.call_count):
            # Ollama-style upstreams send each complete call in its own chunk
            # and omit the per-call ``index`` entirely.
            yield ChatStreamChunk(
                content="",
                tool_calls=[
                    {
                        "id": f"call_{index}",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": json.dumps({"q": index})},
                    }
                ],
            )
        yield ChatStreamChunk(content="", finish_reason="tool_calls")


def _router(provider: BaseProvider, *, model: str = "gpt-responses") -> Router:
    router = Router.__new__(Router)
    router.providers = {provider.name: provider}
    router._models_cache = {}
    router._models_cache_ttl = TTLCache(CACHE_TTL_SECONDS)
    router._priorities_cache = TTLCache(CACHE_TTL_SECONDS)
    router._fuzzy_cache = {}
    router._providers_ttl = TTLCache(CACHE_TTL_SECONDS)
    router._model_aliases = None
    router._managed_generation = True
    router._priorities_cache.set(
        PrioritiesConfig(
            priorities=[f"{provider.name}/{model}"],
            fallback=FallbackConfig(strategy=FallbackStrategy.NONE, maxRetries=0),
        )
    )
    router._providers_ttl.set(True)
    return router


def _client(
    provider: _ResponsesOnlyProvider | None = None,
) -> tuple[TestClient, _ResponsesOnlyProvider, Router]:
    provider = provider or _ResponsesOnlyProvider()
    model_router = _router(provider)
    app = FastAPI()
    app.state.reasoning_capsule_codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    app.include_router(gemini_router)
    return TestClient(app), provider, model_router


def _payload() -> dict:
    return {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}


def _first_reasoning_turn(
    client: TestClient,
    model_router: Router,
) -> tuple[dict, str]:
    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        response = client.post(
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:generateContent",
            json=_payload(),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    parts = body["candidates"][0]["content"]["parts"]
    thought = next(part for part in parts if part.get("thought") is True)
    signature = thought["thoughtSignature"]
    capsule = base64.b64decode(signature, validate=True).decode("ascii")
    assert capsule.startswith("rmr1.")
    return body["candidates"][0]["content"], capsule


def _second_turn_payload(model_content: dict, signature: str, *, legacy: bool = False) -> dict:
    replay_content = deepcopy(model_content)
    thought = next(part for part in replay_content["parts"] if part.get("thought") is True)
    thought["thoughtSignature"] = (
        signature if legacy else base64.b64encode(signature.encode("ascii")).decode("ascii")
    )
    return {
        "contents": [
            *_payload()["contents"],
            replay_content,
            {"role": "user", "parts": [{"text": "continue"}]},
        ]
    }


def test_gemini_generate_content_uses_path_model_and_responses_transport() -> None:
    client, provider, model_router = _client()

    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        response = client.post(
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:generateContent",
            json=_payload(),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["modelVersion"] == "github-copilot/gpt-responses"
    assert body["candidates"][0]["content"]["parts"] == [{"text": "hello from responses"}]
    assert provider.requests[0].model == "gpt-responses"
    assert provider.requests[0].input == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "hello"}],
        }
    ]


def _stream_frames(response: httpx.Response) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def _stream_parts(frames: list[dict]) -> list[dict]:
    return [
        part
        for frame in frames
        for candidate in frame.get("candidates", [])
        for part in candidate.get("content", {}).get("parts", [])
    ]


@pytest.mark.parametrize("call_count", [1, 2])
def test_gemini_stream_accepts_legacy_tool_calls_without_index(call_count: int) -> None:
    provider = _LegacyChatToolProvider(call_count=call_count)
    model_router = _router(provider, model="chat-model")
    app = FastAPI()
    app.state.reasoning_capsule_codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    app.include_router(gemini_router)
    client = TestClient(app)

    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        response = client.post(
            "/api/gemini/v1beta/models/legacy-chat/chat-model:streamGenerateContent",
            json={
                **_payload(),
                "tools": [{"functionDeclarations": [{"name": "lookup"}]}],
            },
        )

    assert response.status_code == 200, response.text
    frames = _stream_frames(response)
    assert not [frame for frame in frames if "error" in frame], frames
    assert [part["functionCall"] for part in _stream_parts(frames)] == [
        {"id": f"call_{index}", "name": "lookup", "args": {"q": index}}
        for index in range(call_count)
    ]


def test_gemini_stream_generate_content_uses_method_stream_mode() -> None:
    client, provider, model_router = _client()

    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        with client.stream(
            "POST",
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:streamGenerateContent",
            json=_payload(),
        ) as response:
            body = "".join(response.iter_text())

    assert response.status_code == 200
    assert '"text": "hello"' in body
    assert '"finishReason": "STOP"' in body
    assert body.count('"finishReason": "STOP"') == 1
    assert len(provider.requests) == 1
    assert provider.requests[0].stream is True


@pytest.mark.parametrize("legacy", [False, True])
def test_gemini_two_turn_capsule_replays_full_responses_reasoning_item(legacy: bool) -> None:
    client, provider, model_router = _client(
        _ResponsesOnlyProvider(first_reasoning_item=_RAW_REASONING_ITEM)
    )
    model_content, signature = _first_reasoning_turn(client, model_router)

    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        response = client.post(
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:generateContent",
            json=_second_turn_payload(model_content, signature, legacy=legacy),
        )

    assert response.status_code == 200, response.text
    assert len(provider.requests) == 2
    replay = provider.requests[1]
    assert replay.model == "gpt-responses"
    assert replay.stream is False
    reasoning_items = [
        item for item in replay.input if isinstance(item, dict) and item.get("type") == "reasoning"
    ]
    assert reasoning_items == [_RAW_REASONING_ITEM]
    assert reasoning_items[0]["future_field"] == {"must": ["survive", 2]}


@pytest.mark.parametrize("legacy", [False, True])
def test_gemini_tampered_capsule_fails_before_provider_io(legacy: bool) -> None:
    client, provider, model_router = _client(
        _ResponsesOnlyProvider(first_reasoning_item=_RAW_REASONING_ITEM)
    )
    model_content, signature = _first_reasoning_turn(client, model_router)
    tampered = f"{signature[:-1]}{'A' if signature[-1] != 'A' else 'B'}"

    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        response = client.post(
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:generateContent",
            json=_second_turn_payload(model_content, tampered, legacy=legacy),
        )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["message"] == "Invalid reasoning capsule"
    assert len(provider.requests) == 1


@pytest.mark.parametrize("legacy", [False, True])
def test_gemini_unknown_capsule_version_fails_before_provider_io(legacy: bool) -> None:
    client, provider, model_router = _client(
        _ResponsesOnlyProvider(first_reasoning_item=_RAW_REASONING_ITEM)
    )
    model_content, signature = _first_reasoning_turn(client, model_router)
    unknown_version = signature.replace("rmr1.", "rmr2.", 1)

    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        response = client.post(
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:generateContent",
            json=_second_turn_payload(model_content, unknown_version, legacy=legacy),
        )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["message"] == "Invalid reasoning capsule"
    assert len(provider.requests) == 1


@pytest.mark.parametrize("legacy", [False, True])
def test_gemini_capsule_provenance_mismatch_fails_before_provider_io(legacy: bool) -> None:
    client, provider, model_router = _client(
        _ResponsesOnlyProvider(first_reasoning_item=_RAW_REASONING_ITEM)
    )
    model_content, signature = _first_reasoning_turn(client, model_router)
    codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    original = codec.unseal_for_routing(signature)
    mismatched = codec.seal(
        ReasoningCapsulePayload(
            provider=original.provider,
            model="other-responses-model",
            transport=original.transport,
            item_id=original.item_id,
            opaque_state=original.opaque_state,
        )
    )

    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        response = client.post(
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:generateContent",
            json=_second_turn_payload(model_content, mismatched, legacy=legacy),
        )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["message"] == "Invalid reasoning capsule"
    assert len(provider.requests) == 1


def test_gemini_stream_capsule_is_base64_and_replays_full_reasoning_item() -> None:
    client, provider, model_router = _client(
        _ResponsesOnlyProvider(first_reasoning_item=_RAW_REASONING_ITEM)
    )
    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        response = client.post(
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:streamGenerateContent",
            json=_payload(),
        )

    assert response.status_code == 200, response.text
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    parts = [
        part
        for frame in frames
        for candidate in frame.get("candidates", [])
        for part in candidate.get("content", {}).get("parts", [])
    ]
    signed_part = next(part for part in parts if part.get("thoughtSignature"))
    capsule = base64.b64decode(signed_part["thoughtSignature"], validate=True).decode("ascii")
    assert capsule.startswith("rmr1.")
    # Gemini clients aggregate thought deltas with the final signature-only part.
    signed_part["text"] = "".join(part["text"] for part in parts if part.get("thought"))
    model_content = {
        "role": "model",
        "parts": [signed_part, *(part for part in parts if not part.get("thought"))],
    }

    with patch("router_maestro.server.routes.gemini.get_router", return_value=model_router):
        replay = client.post(
            "/api/gemini/v1beta/models/github-copilot/gpt-responses:generateContent",
            json=_second_turn_payload(model_content, capsule),
        )

    assert replay.status_code == 200, replay.text
    assert len(provider.requests) == 2
    assert [
        item
        for item in provider.requests[1].input
        if isinstance(item, dict) and item.get("type") == "reasoning"
    ] == [_RAW_REASONING_ITEM]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("tool_call_count", [0, 1, 2])
async def test_gemini_copilot_chat_signature_and_tool_results_replay(
    monkeypatch: pytest.MonkeyPatch, stream: bool, legacy: bool, tool_call_count: int
) -> None:
    model = "gemini-4-neon"
    public_model = f"github-copilot/{model}"
    requests: list[dict] = []
    tool_calls = [
        {
            "id": f"call_lookup_{index}",
            "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"q": index})},
        }
        for index in range(tool_call_count)
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == model
        requests.append(body)
        first_turn = len(requests) == 1
        message: dict[str, Any] = (
            {
                "role": "assistant",
                "content": "hello from copilot",
                "reasoning_text": "private plan",
                "reasoning_opaque": "opaque-copilot-state",
                **({"tool_calls": tool_calls} if tool_calls else {}),
            }
            if first_turn
            else {"role": "assistant", "content": "complete"}
        )
        response = {
            "id": f"chatcmpl_{len(requests)}",
            "model": model,
            "object": "chat.completion",
            "created": 1_723_456_789,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if first_turn and tool_calls else "stop",
                }
            ],
        }
        if not body["stream"]:
            return httpx.Response(200, json=response)
        delta = deepcopy(message)
        if first_turn and tool_calls:
            delta["tool_calls"] = [
                {"index": index, **call} for index, call in enumerate(tool_calls)
            ]
        frames = [
            {
                **response,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            },
            {
                **response,
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": response["choices"][0]["finish_reason"],
                    }
                ],
            },
        ]
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    provider = CopilotProvider()
    provider._cached_token = "test-token"
    monkeypatch.setattr(provider, "ensure_token", AsyncMock())
    monkeypatch.setattr(provider, "is_authenticated", lambda: True)
    monkeypatch.setattr(
        provider,
        "list_models",
        AsyncMock(
            return_value=[
                ModelInfo(
                    id=model,
                    name=model,
                    provider=provider.name,
                    supported_endpoints=("/chat/completions",),
                )
            ]
        ),
    )
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    model_router = _router(provider, model=model)
    codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    tools = {"tools": [{"functionDeclarations": [{"name": "lookup"}]}]} if tool_calls else {}
    pipeline = build_generation_pipeline(
        model_router,
        codec,
        WireProtocol.GEMINI,
        {**_payload(), **tools},
        path="/api/gemini/v1beta/models/test:generateContent",
        model=public_model,
        stream=stream,
    )

    try:
        if stream:
            opened = await pipeline.dispatcher.dispatch_stream(model_router, pipeline.envelope)
            frames = [
                frame
                async for frame in pipeline.responses.encode_stream(
                    opened, pipeline.envelope.runtime
                )
            ]
            parts = [
                part
                for frame in frames
                for candidate in frame.get("candidates", [])
                for part in candidate.get("content", {}).get("parts", [])
            ]
            thought = next(part for part in parts if part.get("thoughtSignature"))
            thought["text"] = "".join(part["text"] for part in parts if part.get("thought"))
            model_content = {
                "role": "model",
                "parts": [thought, *(part for part in parts if not part.get("thought"))],
            }
        else:
            result = await pipeline.dispatcher.dispatch(model_router, pipeline.envelope)
            response = await pipeline.responses.encode_result(result, pipeline.envelope.runtime)
            model_content = response["candidates"][0]["content"]
            thought = next(part for part in model_content["parts"] if part.get("thought"))

        capsule = base64.b64decode(thought["thoughtSignature"], validate=True).decode("ascii")
        assert capsule.startswith("rmr1.")
        replay_payload = _second_turn_payload(model_content, capsule, legacy=legacy)
        if tool_calls:
            assert [
                part["functionCall"] for part in model_content["parts"] if "functionCall" in part
            ] == [
                {"id": call["id"], "name": "lookup", "args": {"q": index}}
                for index, call in enumerate(tool_calls)
            ]
            replay_payload["contents"][-1] = {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": call["id"],
                            "name": "lookup",
                            "response": {"value": index},
                        }
                    }
                    for index, call in reversed(list(enumerate(tool_calls)))
                ],
            }
        replay = build_generation_pipeline(
            model_router,
            codec,
            WireProtocol.GEMINI,
            {**replay_payload, **tools},
            path="/api/gemini/v1beta/models/test:generateContent",
            model=public_model,
            stream=stream,
        )
        if stream:
            opened = await replay.dispatcher.dispatch_stream(model_router, replay.envelope)
            frames = [
                frame
                async for frame in replay.responses.encode_stream(opened, replay.envelope.runtime)
            ]
            final_parts = [
                part
                for frame in frames
                for candidate in frame.get("candidates", [])
                for part in candidate.get("content", {}).get("parts", [])
            ]
        else:
            result = await replay.dispatcher.dispatch(model_router, replay.envelope)
            response = await replay.responses.encode_result(result, replay.envelope.runtime)
            final_parts = response["candidates"][0]["content"]["parts"]
    finally:
        await provider.close()

    # A stream finishes on a chunk with one empty text part so chat helpers keep the turn.
    assert [part for part in final_parts if part != {"text": ""}] == [{"text": "complete"}]
    assert len(requests) == 2
    assert all(request["stream"] is stream for request in requests)
    assistant = next(
        message for message in requests[1]["messages"] if message["role"] == "assistant"
    )
    assert assistant["content"] == "hello from copilot"
    assert assistant["reasoning_text"] == "private plan"
    assert assistant["reasoning_opaque"] == "opaque-copilot-state"
    if tool_calls:
        assert [
            (call["id"], call["function"]["name"], json.loads(call["function"]["arguments"]))
            for call in assistant["tool_calls"]
        ] == [(call["id"], "lookup", {"q": index}) for index, call in enumerate(tool_calls)]
        tool_messages = [
            message for message in requests[1]["messages"] if message["role"] == "tool"
        ]
        assert [message["tool_call_id"] for message in tool_messages] == [
            call["id"] for call in reversed(tool_calls)
        ]
        assert [json.loads(message["content"]) for message in tool_messages] == [
            {"value": index} for index in reversed(range(tool_call_count))
        ]


def _chat_signature(
    model: str, *, provider: str = "github-copilot", binding: str = COPILOT_OPENAI_CHAT_BINDING
) -> str:
    capsule = ReasoningCapsuleCodec(_CAPSULE_KEY).seal(
        ReasoningCapsulePayload(
            provider=provider,
            model=model,
            transport=binding,
            item_id="chat-reasoning-1",
            opaque_state=serialize_opaque_state(f"private-{model}"),
        )
    )
    return base64.b64encode(capsule.encode()).decode()


@pytest.fixture()
def gemini_chat_client(monkeypatch):
    provider = CopilotProvider()
    provider._cached_token = "test-token"
    monkeypatch.setattr(provider, "ensure_token", AsyncMock())
    monkeypatch.setattr(provider, "is_authenticated", lambda: True)
    ids = ["gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen", "gpt-4o"]
    models = [
        ModelInfo(id=m, name=m, provider=provider.name, supported_endpoints=("/chat/completions",))
        for m in ids
    ]
    monkeypatch.setattr(provider, "list_models", AsyncMock(return_value=models))
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        header = {"id": "chatcmpl_1", "created": 1, "model": body["model"]}
        reply = {"role": "assistant", "content": "ok"}
        if not body["stream"]:
            choice = {"index": 0, "message": reply, "finish_reason": "stop"}
            return httpx.Response(
                200, json={**header, "object": "chat.completion", "choices": [choice]}
            )
        frames = []
        for delta, reason in [(reply, None), ({}, "stop")]:
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            frame = {**header, "object": "chat.completion.chunk", "choices": [choice]}
            frames.append(f"data: {json.dumps(frame)}\n\n")
        return httpx.Response(
            200,
            text="".join(frames) + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    router = _router(provider, model=ids[0])
    router._model_aliases = {"work": "github-copilot/gemini-4-carbon"}
    app = FastAPI()
    app.state.reasoning_capsule_codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    app.include_router(gemini_router)
    with patch("router_maestro.server.routes.gemini.get_router", return_value=router):
        with TestClient(app) as client:
            yield client, sent
            assert client.portal is not None
            client.portal.call(provider.close)


@pytest.mark.parametrize("method", ["generateContent", "streamGenerateContent"])
@pytest.mark.parametrize("resolution", [None, {"level": "MEDIA_RESOLUTION_HIGH"}])
def test_antigravity_read_file_image_follows_parallel_tool_results(
    gemini_chat_client, method, resolution
):
    client, sent = gemini_chat_client
    model = "gemini-4-neon"
    # agy 1.6.1 can put the same resolution on the result and on the image.
    hint = {"mediaResolution": resolution} if resolution else {}
    calls = [{"id": key, "name": "read_file"} for key in ("photo", "notes")]
    photo = {
        **calls[0],
        "response": {"output": "Showing binary file of type image/jpeg"},
        "parts": [{"inlineData": {"mimeType": "image/jpeg", "data": "/9j/"}, **hint}],
    }
    notes = {**calls[1], "response": {"output": "hello"}}
    payload = {
        "contents": [
            {"role": "user", "parts": [{"text": "read both files"}]},
            {
                "role": "model",
                "parts": [
                    {"functionCall": calls[0], "thoughtSignature": _chat_signature(model)},
                    {"functionCall": calls[1]},
                ],
            },
            {
                "role": "model",
                "parts": [{"functionResponse": photo, **hint}, {"functionResponse": notes}],
            },
        ]
    }
    response = client.post(
        f"/api/gemini/v1beta/models/github-copilot/{model}:{method}", json=payload
    )
    assert response.status_code == 200, response.text
    assert len(sent) == 1
    messages = sent[0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool", "user"]
    assert messages[1]["reasoning_opaque"] == f"private-{model}"
    assert [m["tool_call_id"] for m in messages[2:4]] == ["photo", "notes"]
    assert [json.loads(m["content"]) for m in messages[2:4]] == [
        photo["response"],
        notes["response"],
    ]
    image = {"url": "data:image/jpeg;base64,/9j/"}
    if resolution:
        image["detail"] = "high"
    assert messages[4]["content"] == [{"type": "image_url", "image_url": image}]


@pytest.mark.parametrize("method", ["generateContent", "streamGenerateContent"])
@pytest.mark.parametrize("target", ["gemini-4-carbon", "gemini-4-hydrogen", "work"])
def test_gemini_model_switch_preserves_conversation_and_drops_old_reasoning(
    gemini_chat_client, method, target
):
    client, sent = gemini_chat_client
    signature = _chat_signature("gemini-4-neon")
    history = [
        {"role": "user", "parts": [{"text": "hello"}]},
        {"role": "model", "parts": [{"thought": True, "text": "private plan"}]},
        {
            "role": "model",
            "parts": [
                {"text": "checking"},
                {"thought": True, "text": "", "thoughtSignature": signature},
                {
                    "functionCall": {"name": "lookup", "id": "t1", "args": {"q": 4}},
                    "thoughtSignature": signature,
                },
            ],
        },
        {
            "role": "model",
            "parts": [
                {"functionResponse": {"name": "lookup", "id": "t1", "response": {"value": 42}}}
            ],
        },
        {"role": "model", "parts": [{"text": "done", "thoughtSignature": signature}]},
        {"role": "user", "parts": [{"text": "continue"}]},
    ]
    body = {"contents": history, "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}
    response = client.post(f"/api/gemini/v1beta/models/{target}:{method}", json=body)
    assert response.status_code == 200, response.text
    assert len(sent) == 1
    request = sent[0]
    assert request["model"] == ("gemini-4-carbon" if target == "work" else target)
    assert request["reasoning_effort"] == "high"
    assert "private" not in json.dumps(request)
    assert "reasoning_opaque" not in json.dumps(request)
    assert "reasoning_content" not in json.dumps(request)
    assert signature not in json.dumps(request)
    messages = request["messages"]
    assert [m["content"] for m in messages if m["role"] != "tool"] == [
        "hello",
        "checking",
        "done",
        "continue",
    ]
    assert messages[1]["tool_calls"][0]["id"] == messages[2]["tool_call_id"] == "t1"
    assert json.loads(messages[2]["content"]) == {"value": 42}


@pytest.mark.parametrize("target", ["gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen"])
def test_gemini_mixed_history_only_replays_the_selected_models_state(gemini_chat_client, target):
    client, sent = gemini_chat_client
    turns = []
    for model in ["gemini-4-neon", "gemini-4-carbon"]:
        turns.extend(
            [
                {"role": "user", "parts": [{"text": "hello"}]},
                {
                    "role": "model",
                    "parts": [
                        {
                            "thought": True,
                            "text": f"plan-{model}",
                            "thoughtSignature": _chat_signature(model),
                        },
                        {"text": "answer"},
                    ],
                },
            ]
        )
    turns.append({"role": "user", "parts": [{"text": "continue"}]})
    response = client.post(
        f"/api/gemini/v1beta/models/github-copilot/{target}:generateContent",
        json={"contents": turns},
    )
    assert response.status_code == 200, response.text
    assert len(sent) == 1
    assert sent[0]["model"] == target
    assistants = [m for m in sent[0]["messages"] if m["role"] == "assistant"]
    assert len(assistants) == 2
    for model, message in zip(("gemini-4-neon", "gemini-4-carbon"), assistants, strict=True):
        assert message["content"] == "answer"
        if target == model:
            assert message["reasoning_opaque"] == f"private-{model}"
            assert message["reasoning_text"] == f"plan-{model}"
        else:
            assert message == {"role": "assistant", "content": "answer"}


@pytest.mark.parametrize("fault", ["tamper", "provider", "transport", "other-family", "auto"])
def test_gemini_switch_cannot_relax_other_affinity_checks(gemini_chat_client, fault):
    client, sent = gemini_chat_client
    model = "gemini-4-neon"
    signature = _chat_signature(model)
    if fault == "tamper":
        signature = base64.b64encode(base64.b64decode(signature) + b"x").decode()
    elif fault == "provider":
        signature = _chat_signature(model, provider="other")
    elif fault == "transport":
        signature = _chat_signature(model, binding="missing")
    target = {"other-family": "gpt-4o", "auto": "router-maestro"}.get(fault, "gemini-4-carbon")
    turns = [
        {"role": "model", "parts": [{"text": "old", "thoughtSignature": signature}]},
        {"role": "user", "parts": [{"text": "hello"}]},
    ]
    if fault == "auto":
        turns.append(
            {
                "role": "model",
                "parts": [{"text": "new", "thoughtSignature": _chat_signature("gemini-4-carbon")}],
            }
        )
    response = client.post(
        f"/api/gemini/v1beta/models/{target}:generateContent", json={"contents": turns}
    )
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Invalid reasoning capsule"
    assert sent == []


def test_gemini_bare_switch_keeps_origin_provider_when_another_provider_shares_model_id(
    monkeypatch,
):
    from router_maestro.config import FallbackConfig, FallbackStrategy, PrioritiesConfig

    copilot = CopilotProvider()
    copilot._cached_token = "test-token"
    monkeypatch.setattr(copilot, "ensure_token", AsyncMock())
    monkeypatch.setattr(copilot, "is_authenticated", lambda: True)
    monkeypatch.setattr(
        copilot,
        "list_models",
        AsyncMock(
            return_value=[
                ModelInfo(
                    id=m,
                    name=m,
                    provider=copilot.name,
                    supported_endpoints=("/chat/completions",),
                )
                for m in ("gemini-4-neon", "gemini-4-carbon")
            ]
        ),
    )
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_1",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    class _OtherProvider(BaseProvider):
        name = "custom"

        def is_authenticated(self) -> bool:
            return True

        async def list_models(self) -> list[ModelInfo]:
            return [ModelInfo(id="gemini-4-carbon", name="Carbon", provider=self.name)]

        async def chat_completion(self, request: ChatRequest) -> ChatResponse:
            raise AssertionError("custom provider must not be called")

    copilot._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    other = _OtherProvider()
    router = _router(copilot, model="gemini-4-neon")
    router.providers = {"custom": other, "github-copilot": copilot}
    router._models_cache.clear()
    router._models_cache_ttl.clear()
    router._priorities_cache.set(
        PrioritiesConfig(
            priorities=["custom/gemini-4-carbon", "github-copilot/gemini-4-carbon"],
            fallback=FallbackConfig(strategy=FallbackStrategy.NONE, maxRetries=0),
        )
    )
    app = FastAPI()
    app.state.reasoning_capsule_codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    app.include_router(gemini_router)
    turns = [
        {
            "role": "model",
            "parts": [{"text": "old", "thoughtSignature": _chat_signature("gemini-4-neon")}],
        },
        {"role": "user", "parts": [{"text": "hello"}]},
    ]
    with patch("router_maestro.server.routes.gemini.get_router", return_value=router):
        with TestClient(app) as client:
            ok = client.post(
                "/api/gemini/v1beta/models/gemini-4-carbon:generateContent",
                json={"contents": turns},
            )
            assert ok.status_code == 200, ok.text
            assert len(sent) == 1 and sent[0]["model"] == "gemini-4-carbon"

            rejected = client.post(
                "/api/gemini/v1beta/models/custom/gemini-4-carbon:generateContent",
                json={"contents": turns},
            )
            assert rejected.status_code == 400
            assert rejected.json()["error"]["message"] == "Invalid reasoning capsule"
            assert client.portal is not None
            client.portal.call(copilot.close)
