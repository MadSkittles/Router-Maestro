"""Gemini client history replay through every upstream protocol.

Gemini clients do not replay a model turn the way Router-Maestro streamed it:

* gemini-cli drops ``thought`` and empty text parts from history and adds the
  ``skip_thought_signature_validator`` sentinel to the first unsigned
  ``functionCall`` of each model turn.
* google-genai chat sessions (``client.chats``/``ai.chats``) record one model
  content per streamed chunk and discard a whole turn when any chunk lacks a
  candidate with non-empty parts.

These tests drive the production dispatcher with a scripted raw binding and
replay turn one exactly as each client family would.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from copy import deepcopy
from typing import Any

import pytest

from router_maestro.config import FallbackConfig, FallbackStrategy, PrioritiesConfig
from router_maestro.protocols import WireProtocol
from router_maestro.providers.base import (
    BaseProvider,
    ChatRequest,
    ChatResponse,
    ChatStreamChunk,
    ModelInfo,
)
from router_maestro.providers.bindings import (
    EndpointBinding,
    PreparedAttempt,
    ProtocolRuntimeOptions,
    ProviderDialect,
)
from router_maestro.routing.capabilities import Operation, ProviderCapabilities
from router_maestro.routing.model_ref import ModelRef
from router_maestro.routing.router import CACHE_TTL_SECONDS, Router
from router_maestro.runtime.reasoning_capsule import ReasoningCapsuleCodec
from router_maestro.server.generation_pipeline import build_generation_pipeline
from router_maestro.utils.cache import TTLCache

_PROVIDER = "scripted"
_MODEL = "scripted-model"
_PUBLIC_MODEL = f"{_PROVIDER}/{_MODEL}"
_CAPSULE_KEY = bytes([47]) * 32
_SENTINEL = "skip_thought_signature_validator"
_TOOLS = [{"functionDeclarations": [{"name": "lookup"}]}]
# Messages requires max_tokens, so every request carries an explicit limit.
_GENERATION = {"maxOutputTokens": 64}
_CALL_ID = {
    WireProtocol.OPENAI_CHAT: "call_1",
    WireProtocol.OPENAI_RESPONSES: "call_1",
    WireProtocol.ANTHROPIC_MESSAGES: "toolu_1",
}
_RESPONSES_REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [{"type": "summary_text", "text": "private summary"}],
    "encrypted_content": "opaque-responses-state",
}
_ANTHROPIC_THINKING = {
    "type": "thinking",
    "thinking": "private plan",
    "signature": "anthropic-signature",
}


def _operations(protocol: WireProtocol) -> frozenset[Operation]:
    return {
        WireProtocol.ANTHROPIC_MESSAGES: frozenset({Operation.NATIVE_ANTHROPIC}),
        WireProtocol.OPENAI_CHAT: frozenset({Operation.CHAT, Operation.CHAT_STREAM}),
        WireProtocol.OPENAI_RESPONSES: frozenset({Operation.RESPONSES, Operation.RESPONSES_STREAM}),
    }[protocol]


def _chat_first_turn(stream: bool) -> Any:
    message = {
        "role": "assistant",
        "content": "Let me check.",
        "reasoning_text": "private plan",
        "reasoning_opaque": "opaque-chat-state",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q":1}'},
            }
        ],
    }
    base = {"id": "chatcmpl_1", "created": 1, "model": _MODEL}
    usage = {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    if not stream:
        return {
            **base,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            "usage": usage,
        }
    deltas: list[dict[str, Any]] = [
        {"role": "assistant", "reasoning_text": "private plan"},
        # Copilot sends the opaque state after visible text has started.
        {"content": "Let me check.", "reasoning_opaque": "opaque-chat-state"},
        {"tool_calls": [{"index": 0, **message["tool_calls"][0]}]},
    ]
    chunks = [
        {
            **base,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        for delta in deltas
    ]
    chunks.append(
        {
            **base,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": usage,
        }
    )
    return chunks


def _chat_final_turn(stream: bool) -> Any:
    base = {"id": "chatcmpl_2", "created": 2, "model": _MODEL}
    if not stream:
        return {
            **base,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "complete"},
                    "finish_reason": "stop",
                }
            ],
        }
    return [
        {
            **base,
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "complete"},
                    "finish_reason": "stop",
                }
            ],
        }
    ]


def _responses_envelope(**overrides: Any) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": _MODEL,
        "status": "completed",
        "output": [],
        "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        "error": None,
        "incomplete_details": None,
        **overrides,
    }


def _responses_first_turn(stream: bool) -> Any:
    call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "lookup",
        "arguments": '{"q":1}',
        "status": "completed",
    }
    if not stream:
        return _responses_envelope(output=[_RESPONSES_REASONING, call])
    started = _responses_envelope(status="in_progress", usage=None)
    return [
        {"type": "response.created", "response": started},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "summary": []},
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "delta": "private summary",
        },
        {"type": "response.output_item.done", "output_index": 0, "item": _RESPONSES_REASONING},
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {**call, "arguments": "", "status": "in_progress"},
        },
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_1",
            "output_index": 1,
            "delta": call["arguments"],
        },
        {
            "type": "response.function_call_arguments.done",
            "item_id": "fc_1",
            "output_index": 1,
            "arguments": call["arguments"],
        },
        {"type": "response.output_item.done", "output_index": 1, "item": call},
        {
            "type": "response.completed",
            "response": _responses_envelope(output=[_RESPONSES_REASONING, call]),
        },
    ]


def _responses_final_turn(stream: bool) -> Any:
    message = {
        "type": "message",
        "id": "msg_2",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "complete", "annotations": []}],
    }
    if not stream:
        return _responses_envelope(id="resp_2", output=[message])
    return [
        {
            "type": "response.created",
            "response": _responses_envelope(id="resp_2", status="in_progress", usage=None),
        },
        {
            "type": "response.output_text.delta",
            "item_id": "msg_2",
            "output_index": 0,
            "content_index": 0,
            "delta": "complete",
        },
        {
            "type": "response.completed",
            "response": _responses_envelope(id="resp_2", output=[message]),
        },
    ]


def _anthropic_message(content: list[dict[str, Any]], stop_reason: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": _MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 4},
    }


def _anthropic_first_turn(stream: bool) -> Any:
    tool_use = {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": 1}}
    if not stream:
        return _anthropic_message([_ANTHROPIC_THINKING, tool_use], "tool_use")
    started = _anthropic_message([], "tool_use") | {"stop_reason": None}
    return [
        {"type": "message_start", "message": started},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "private plan"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "anthropic-signature"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {**tool_use, "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"q":1}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 4},
        },
        {"type": "message_stop"},
    ]


def _anthropic_final_turn(stream: bool) -> Any:
    if not stream:
        return _anthropic_message([{"type": "text", "text": "complete"}], "end_turn")
    started = _anthropic_message([], "end_turn") | {"stop_reason": None}
    return [
        {"type": "message_start", "message": started},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "complete"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ]


_TURNS = {
    WireProtocol.OPENAI_CHAT: (_chat_first_turn, _chat_final_turn),
    WireProtocol.OPENAI_RESPONSES: (_responses_first_turn, _responses_final_turn),
    WireProtocol.ANTHROPIC_MESSAGES: (_anthropic_first_turn, _anthropic_final_turn),
}


def _chat_text_turn(stream: bool) -> Any:
    message = {
        "role": "assistant",
        "content": "Hello there.",
        "reasoning_text": "private plan",
        "reasoning_opaque": "opaque-chat-state",
    }
    base = {"id": "chatcmpl_1", "created": 1, "model": _MODEL}
    if not stream:
        return {
            **base,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        }
    deltas = [
        {"role": "assistant", "reasoning_text": "private plan"},
        {"content": "Hello there.", "reasoning_opaque": "opaque-chat-state"},
    ]
    return [
        {
            **base,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        for delta in deltas
    ] + [
        {
            **base,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    ]


def _responses_text_turn(stream: bool) -> Any:
    message = {
        "type": "message",
        "id": "msg_1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Hello there.", "annotations": []}],
    }
    if not stream:
        return _responses_envelope(output=[_RESPONSES_REASONING, message])
    return [
        {
            "type": "response.created",
            "response": _responses_envelope(status="in_progress", usage=None),
        },
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "summary": []},
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "delta": "private summary",
        },
        {"type": "response.output_item.done", "output_index": 0, "item": _RESPONSES_REASONING},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 1,
            "content_index": 0,
            "delta": "Hello there.",
        },
        {"type": "response.output_item.done", "output_index": 1, "item": message},
        {
            "type": "response.completed",
            "response": _responses_envelope(output=[_RESPONSES_REASONING, message]),
        },
    ]


def _anthropic_text_turn(stream: bool) -> Any:
    text_block = {"type": "text", "text": "Hello there."}
    if not stream:
        return _anthropic_message([_ANTHROPIC_THINKING, text_block], "end_turn")
    started = _anthropic_message([], "end_turn") | {"stop_reason": None}
    return [
        {"type": "message_start", "message": started},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "private plan"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "anthropic-signature"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "Hello there."},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 4},
        },
        {"type": "message_stop"},
    ]


_TEXT_TURNS = {
    WireProtocol.OPENAI_CHAT: (_chat_text_turn, _chat_final_turn),
    WireProtocol.OPENAI_RESPONSES: (_responses_text_turn, _responses_final_turn),
    WireProtocol.ANTHROPIC_MESSAGES: (_anthropic_text_turn, _anthropic_final_turn),
}


class _ScriptedDialect(ProviderDialect):
    @property
    def id(self) -> str:
        return "scripted-dialect"

    async def prepare_attempt(
        self,
        *,
        binding_id: str,
        protocol: WireProtocol,
        model: ModelRef,
        payload: Mapping[str, Any],
        stream: bool,
        request_context,
    ) -> PreparedAttempt:
        del request_context
        outbound = deepcopy(dict(payload))
        outbound["model"] = model.upstream_id
        return PreparedAttempt(
            binding_id=binding_id,
            protocol=protocol,
            model=model,
            url="https://scripted.invalid/v1",
            payload=outbound,
            stream=stream,
        )


class _ScriptedExecutor:
    def __init__(self, provider: _ScriptedProvider) -> None:
        self.provider = provider

    def _turn(self, attempt: PreparedAttempt, *, stream: bool) -> Any:
        self.provider.requests.append(dict(attempt.payload))
        first, final = self.provider.turns
        return (first if len(self.provider.requests) == 1 else final)(stream)

    async def execute(self, attempt: PreparedAttempt) -> Mapping[str, Any]:
        return self._turn(attempt, stream=False)

    def execute_stream(self, attempt: PreparedAttempt) -> AsyncIterator[Mapping[str, Any]]:
        frames = self._turn(attempt, stream=True)

        async def iterate() -> AsyncIterator[Mapping[str, Any]]:
            for frame in frames:
                yield frame

        return iterate()


class _ScriptedProvider(BaseProvider):
    name = _PROVIDER

    def __init__(self, protocol: WireProtocol) -> None:
        self.protocol = protocol
        self.turns = _TURNS[protocol]
        self.requests: list[dict[str, Any]] = []
        self.binding = EndpointBinding(
            id=f"scripted-{protocol.value}",
            protocol=protocol,
            capabilities=ProviderCapabilities(operations=_operations(protocol)),
            dialect=_ScriptedDialect(),
            executor=_ScriptedExecutor(self),
            # Mirror the Copilot codec deviations for each protocol.
            runtime_options=ProtocolRuntimeOptions(
                allow_reasoning_opaque=protocol is WireProtocol.OPENAI_CHAT,
                allow_per_event_response_ids=protocol is WireProtocol.OPENAI_RESPONSES,
                defer_intermediate_item_ids=protocol is WireProtocol.OPENAI_RESPONSES,
            ),
        )

    @property
    def transport_policy(self):
        from router_maestro.routing.transport_policy import COMPATIBILITY_TRANSPORT_POLICY

        return COMPATIBILITY_TRANSPORT_POLICY

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self.binding.capabilities

    def bindings(self) -> tuple[EndpointBinding, ...]:
        return (self.binding,)

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id=_MODEL, name=_MODEL, provider=self.name)]

    def is_authenticated(self) -> bool:
        return True

    async def chat_completion(self, request: ChatRequest) -> ChatResponse:
        raise AssertionError(f"legacy chat execution was selected for {request.model}")

    async def chat_completion_stream(
        self,
        request: ChatRequest,
    ) -> AsyncIterator[ChatStreamChunk]:
        raise AssertionError(f"legacy chat stream was selected for {request.model}")
        if False:  # pragma: no cover - keeps this an async generator
            yield ChatStreamChunk(content="")


def _router(provider: _ScriptedProvider) -> Router:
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
            priorities=[_PUBLIC_MODEL],
            fallback=FallbackConfig(strategy=FallbackStrategy.NONE, maxRetries=0),
        )
    )
    router._providers_ttl.set(True)
    return router


async def _generate(
    router: Router,
    codec: ReasoningCapsuleCodec,
    payload: dict[str, Any],
    *,
    stream: bool,
) -> list[dict[str, Any]]:
    """Return every downstream Gemini response object for one request."""
    pipeline = build_generation_pipeline(
        router,
        codec,
        WireProtocol.GEMINI,
        payload,
        path="/api/gemini/v1beta/models/test:generateContent",
        model=_PUBLIC_MODEL,
        stream=stream,
    )
    if stream:
        opened = await pipeline.dispatcher.dispatch_stream(router, pipeline.envelope)
        return [
            dict(frame)
            async for frame in pipeline.responses.encode_stream(opened, pipeline.envelope.runtime)
        ]
    result = await pipeline.dispatcher.dispatch(router, pipeline.envelope)
    return [dict(await pipeline.responses.encode_result(result, pipeline.envelope.runtime))]


def _assert_every_frame_is_chat_history_valid(frames: list[dict[str, Any]]) -> None:
    """google-genai drops the turn unless every chunk has a candidate with parts."""
    for frame in frames:
        assert "error" not in frame, frame
        candidates = frame.get("candidates")
        assert candidates, frame
        parts = candidates[0].get("content", {}).get("parts")
        assert parts, frame
        assert all(part for part in parts), frame
    assert frames[-1]["candidates"][0]["finishReason"] == "STOP"
    assert "usageMetadata" in frames[-1]


def _genai_chat_history(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # google-genai chat sessions keep one model content per received chunk.
    return [deepcopy(frame["candidates"][0]["content"]) for frame in frames]


def _is_empty_text(part: Mapping[str, Any]) -> bool:
    return not part.get("text") and set(part) <= {"text", "thought", "thoughtSignature"}


def _gemini_cli_history(
    frames: list[dict[str, Any]],
    *,
    strip_signatures: bool = False,
) -> list[dict[str, Any]]:
    parts = [
        deepcopy(part)
        for content in _genai_chat_history(frames)
        for part in content["parts"]
        if not part.get("thought") and not _is_empty_text(part)
    ]
    if strip_signatures:
        for part in parts:
            part.pop("thoughtSignature", None)
    for part in parts:
        if "functionCall" in part:
            part.setdefault("thoughtSignature", _SENTINEL)
            break
    return [{"role": "model", "parts": parts}]


def _first_payload() -> dict[str, Any]:
    return {
        "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
        "tools": _TOOLS,
        "generationConfig": _GENERATION,
    }


def _relocated_signature_history(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop thought parts, keeping their signature on the turn's first unsigned part.

    This mirrors the Antigravity history that put a signature on ``parts[0]``.
    """
    parts: list[dict[str, Any]] = []
    dropped: str | None = None
    for content in _genai_chat_history(frames):
        for part in content["parts"]:
            if part.get("thought"):
                dropped = dropped or part.get("thoughtSignature")
            elif not _is_empty_text(part):
                parts.append(deepcopy(part))
    if dropped is not None:
        unsigned = next((part for part in parts if "thoughtSignature" not in part), None)
        if unsigned is not None:
            unsigned["thoughtSignature"] = dropped
    return [{"role": "model", "parts": parts}]


def _replay_payload(history: list[dict[str, Any]], call_id: str) -> dict[str, Any]:
    return {
        "contents": [
            {"role": "user", "parts": [{"text": "hello"}]},
            *history,
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": call_id,
                            "name": "lookup",
                            "response": {"value": 1},
                        }
                    }
                ],
            },
        ],
        "tools": _TOOLS,
        "generationConfig": _GENERATION,
    }


def _final_text(frames: list[dict[str, Any]]) -> str:
    return "".join(
        part.get("text", "")
        for frame in frames
        for candidate in frame.get("candidates", [])
        for part in candidate.get("content", {}).get("parts", [])
        if not part.get("thought")
    )


def _assert_chat_replay(request: Mapping[str, Any], *, reasoning_text: str | None) -> None:
    messages = request["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "tool"]
    assistant = messages[1]
    assert assistant["content"] == "Let me check."
    assert [
        (call["id"], call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in assistant["tool_calls"]
    ] == [("call_1", "lookup", {"q": 1})]
    if reasoning_text is None:
        assert "reasoning_opaque" not in assistant
    else:
        assert assistant["reasoning_opaque"] == "opaque-chat-state"
        assert assistant["reasoning_text"] == reasoning_text
    assert messages[2]["tool_call_id"] == "call_1"
    assert json.loads(messages[2]["content"]) == {"value": 1}


def _assert_responses_replay(request: Mapping[str, Any]) -> None:
    items = request["input"]
    assert [item.get("type") for item in items] == [
        "message",
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert items[1] == _RESPONSES_REASONING
    assert items[2]["call_id"] == "call_1"
    assert json.loads(items[2]["arguments"]) == {"q": 1}
    assert items[3]["call_id"] == "call_1"
    assert json.loads(items[3]["output"]) == {"value": 1}


def _assert_anthropic_replay(request: Mapping[str, Any]) -> None:
    messages = request["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == [
        _ANTHROPIC_THINKING,
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": 1}},
    ]
    result = messages[2]["content"][0]
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "toolu_1"


_TARGETS = [
    pytest.param(WireProtocol.OPENAI_CHAT, id="chat"),
    pytest.param(WireProtocol.OPENAI_RESPONSES, id="responses"),
    pytest.param(WireProtocol.ANTHROPIC_MESSAGES, id="messages"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "response"])
@pytest.mark.parametrize("client", ["gemini-cli", "genai-chat", "relocated-signature"])
@pytest.mark.parametrize("target", _TARGETS)
async def test_gemini_client_history_replays_reasoning_and_tool_loop(
    target: WireProtocol,
    client: str,
    stream: bool,
) -> None:
    provider = _ScriptedProvider(target)
    router = _router(provider)
    codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    first_payload = _first_payload()

    frames = await _generate(router, codec, first_payload, stream=stream)
    if stream:
        _assert_every_frame_is_chat_history_valid(frames)
    history = {
        "gemini-cli": _gemini_cli_history,
        "genai-chat": _genai_chat_history,
        "relocated-signature": _relocated_signature_history,
    }[client](frames)
    replay = await _generate(
        router,
        codec,
        _replay_payload(history, _CALL_ID[target]),
        stream=stream,
    )

    assert _final_text(replay) == "complete"
    assert len(provider.requests) == 2
    second = provider.requests[1]
    if target is WireProtocol.OPENAI_CHAT:
        # Only genai chats replay thought text; the opaque state survives either way.
        _assert_chat_replay(
            second,
            reasoning_text="private plan" if client == "genai-chat" else "",
        )
    elif target is WireProtocol.OPENAI_RESPONSES:
        _assert_responses_replay(second)
    else:
        _assert_anthropic_replay(second)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "response"])
async def test_gemini_cli_sentinel_signature_does_not_block_chat_replay(stream: bool) -> None:
    provider = _ScriptedProvider(WireProtocol.OPENAI_CHAT)
    router = _router(provider)
    codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    first_payload = _first_payload()

    frames = await _generate(router, codec, first_payload, stream=stream)
    # gemini-cli can strip every signature, then patches the first call with its
    # documented validator-bypass sentinel. That sentinel carries no state.
    history = _gemini_cli_history(frames, strip_signatures=True)
    assert history[0]["parts"][1]["thoughtSignature"] == _SENTINEL
    replay = await _generate(router, codec, _replay_payload(history, "call_1"), stream=stream)

    assert _final_text(replay) == "complete"
    _assert_chat_replay(provider.requests[1], reasoning_text=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["HIGH", "XHIGH"])
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "response"])
@pytest.mark.parametrize("target", _TARGETS)
async def test_gemini_thinking_level_reaches_every_transport(
    target: WireProtocol,
    stream: bool,
    level: str,
) -> None:
    provider = _ScriptedProvider(target)
    router = _router(provider)
    payload = _first_payload()
    # Antigravity and other Gemini 3 clients send a level instead of a budget.
    payload["generationConfig"] = {
        **_GENERATION,
        "thinkingConfig": {"thinkingLevel": level, "includeThoughts": True},
    }

    await _generate(router, ReasoningCapsuleCodec(_CAPSULE_KEY), payload, stream=stream)

    upstream = provider.requests[0]
    effort = level.lower()
    if target is WireProtocol.OPENAI_CHAT:
        assert upstream["reasoning_effort"] == effort
    elif target is WireProtocol.OPENAI_RESPONSES:
        assert upstream["reasoning"]["effort"] == effort
    else:
        assert upstream["output_config"]["effort"] == effort


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "response"])
@pytest.mark.parametrize("client", ["relocated-signature", "genai-chat"])
@pytest.mark.parametrize("target", _TARGETS)
async def test_text_turn_signature_replays_reasoning(
    target: WireProtocol,
    client: str,
    stream: bool,
) -> None:
    provider = _ScriptedProvider(target)
    provider.turns = _TEXT_TURNS[target]
    router = _router(provider)
    codec = ReasoningCapsuleCodec(_CAPSULE_KEY)
    first_payload = {
        "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
        "generationConfig": _GENERATION,
    }

    frames = await _generate(router, codec, first_payload, stream=stream)
    history = (
        _relocated_signature_history(frames)
        if client == "relocated-signature"
        else _genai_chat_history(frames)
    )
    if client == "relocated-signature":
        # Without thought parts, the turn's signature now rides on its answer text.
        assert [set(part) for part in history[0]["parts"]] == [{"text", "thoughtSignature"}]
    replay = await _generate(
        router,
        codec,
        {
            "contents": [
                {"role": "user", "parts": [{"text": "hello"}]},
                *history,
                {"role": "user", "parts": [{"text": "continue"}]},
            ],
            "generationConfig": _GENERATION,
        },
        stream=stream,
    )

    assert _final_text(replay) == "complete"
    second = provider.requests[1]
    if target is WireProtocol.OPENAI_CHAT:
        assistant = second["messages"][1]
        assert assistant["content"] == "Hello there."
        assert assistant["reasoning_opaque"] == "opaque-chat-state"
    elif target is WireProtocol.OPENAI_RESPONSES:
        assert [item.get("type") for item in second["input"]] == [
            "message",
            "reasoning",
            "message",
            "message",
        ]
        assert second["input"][1] == _RESPONSES_REASONING
    else:
        assert second["messages"][1]["content"] == [
            _ANTHROPIC_THINKING,
            {"type": "text", "text": "Hello there."},
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["-preview", ""])
async def test_context_alias_serves_gemini_model_absent_from_catalog(suffix: str) -> None:
    provider = _ScriptedProvider(WireProtocol.OPENAI_CHAT)
    provider.turns = _TEXT_TURNS[WireProtocol.OPENAI_CHAT]
    router = _router(provider)
    router._model_aliases = {"gemini-3.1-flash-lite-preview": _PUBLIC_MODEL}
    pipeline = build_generation_pipeline(
        router,
        ReasoningCapsuleCodec(_CAPSULE_KEY),
        WireProtocol.GEMINI,
        {
            "contents": [{"role": "user", "parts": [{"text": "Rate this tool call."}]}],
            # Antigravity's safety rater sends MINIMAL thinking and no tools.
            "generationConfig": {
                "thinkingConfig": {"includeThoughts": True, "thinkingLevel": "MINIMAL"}
            },
        },
        path="/api/gemini/v1beta/models/test:streamGenerateContent",
        model=f"gemini-3.1-flash-lite{suffix}",
        stream=True,
    )

    opened = await pipeline.dispatcher.dispatch_stream(router, pipeline.envelope)
    frames = [
        dict(frame)
        async for frame in pipeline.responses.encode_stream(opened, pipeline.envelope.runtime)
    ]

    assert "Hello there." in _final_text(frames)
    assert provider.requests[0]["model"] == _MODEL
    assert provider.requests[0]["reasoning_effort"] == "minimal"
