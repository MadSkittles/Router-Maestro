"""Live Gemini client history replay through each Copilot transport family.

A Gemini tool loop must survive the way real Gemini clients record history:

* gemini-cli drops ``thought`` and empty text parts, then adds the
  ``skip_thought_signature_validator`` placeholder to the first unsigned
  ``functionCall`` of each model turn.
* google-genai chat sessions (``client.chats``/``ai.chats``) record one model
  content per streamed chunk and keep a turn only when every chunk has a
  candidate with non-empty parts.

Each case runs turn one, replays it as the client would, and sends the tool
result back through the same Copilot model.
"""

from __future__ import annotations

import base64
import binascii
from copy import deepcopy
from typing import Any

import httpx
import pytest

from integration_tests.conftest import (
    assert_http_success,
    bare_model,
    event_payloads,
    gemini_model_path,
    parse_sse_events,
)

_PLACEHOLDER = "skip_thought_signature_validator"
# Enough deliberation that reasoning models emit opaque state before the call,
# and an explicit follow-up so turn two must produce an answer.
_PROMPT = (
    "Think step by step about which city hosted the 2008 Summer Olympics, then call "
    "the get_weather tool for that city. After you receive the result, answer in one "
    "short sentence."
)
_TOOLS = [
    {
        "functionDeclarations": [
            {
                "name": "get_weather",
                "description": "Get weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]
    }
]
# 8192 maps to the `high` effort tier; Messages also needs budget < max tokens.
_THINKING = {
    "maxOutputTokens": 16384,
    "thinkingConfig": {"includeThoughts": True, "thinkingBudget": 8192},
}
_PLAIN = {"maxOutputTokens": 4096}


@pytest.fixture(scope="session")
def gemini_replay_chat_model(gemini_family_models: list[str], copilot_catalog) -> str:
    """A Gemini-family Copilot model served by the Chat transport."""
    for model in gemini_family_models:
        info = copilot_catalog[model]
        if info.feature_capabilities.get("tools") is False:
            continue
        endpoints = info.supported_endpoints
        if endpoints is None or "/chat/completions" in endpoints:
            return model
    pytest.skip("No tool-capable Gemini-family Copilot Chat model is available")


@pytest.fixture(scope="session")
def gemini_replay_messages_model(anthropic_thinking_models: list[str], copilot_catalog) -> str:
    """A Claude thinking model served by the Copilot Messages transport."""
    for model in anthropic_thinking_models:
        endpoints = copilot_catalog[model].supported_endpoints
        if endpoints is None or "/v1/messages" in endpoints:
            return model
    pytest.skip("No Claude thinking model with a Copilot Messages endpoint is available")


_FAMILIES = [
    pytest.param("gemini_replay_chat_model", id="copilot-chat-gemini"),
    pytest.param("gemini_replay_messages_model", id="copilot-messages-claude"),
    pytest.param("responses_only_tool_model", id="copilot-responses-gpt"),
]
_CLIENTS = [
    pytest.param("gemini-cli", False, id="gemini-cli-response"),
    pytest.param("gemini-cli", True, id="gemini-cli-stream"),
    pytest.param("genai-chat", True, id="genai-chat-stream"),
    pytest.param("relocated-signature", True, id="relocated-signature-stream"),
]


def _post(
    client: httpx.Client,
    model: str,
    payload: dict[str, Any],
    *,
    stream: bool,
) -> tuple[int, list[dict[str, Any]], str]:
    method = "streamGenerateContent" if stream else "generateContent"
    path = f"/api/gemini/v1beta/models/{gemini_model_path(model)}:{method}"
    if not stream:
        response = client.post(path, json=payload, timeout=240.0)
        if response.status_code != 200:
            return response.status_code, [], response.text
        return 200, [response.json()], ""
    with client.stream("POST", path, json=payload, timeout=240.0) as response:
        if response.status_code != 200:
            response.read()
            return response.status_code, [], response.text
        assert_http_success(response)
        frames = [frame for frame in event_payloads(parse_sse_events(response))]
    return 200, frames, ""


def _first_turn(
    client: httpx.Client,
    model: str,
    *,
    stream: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run turn one with thinking when the model accepts it, else without."""
    failures = []
    for generation in (_THINKING, _PLAIN):
        payload = {
            "contents": [{"role": "user", "parts": [{"text": _PROMPT}]}],
            "tools": _TOOLS,
            "generationConfig": generation,
        }
        status, frames, body = _post(client, model, payload, stream=stream)
        if status == 200:
            return generation, frames
        failures.append(f"{status}: {body[:500]}")
    pytest.fail(f"{bare_model(model)} rejected turn one: {failures}")


def _assert_chat_history_valid(frames: list[dict[str, Any]]) -> None:
    for frame in frames:
        assert "error" not in frame, frame
        candidates = frame.get("candidates")
        assert candidates, f"chunk without a candidate drops the genai chat turn: {frame}"
        parts = (candidates[0].get("content") or {}).get("parts")
        assert parts and all(parts), f"chunk without parts drops the genai chat turn: {frame}"


def _model_contents(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [deepcopy(frame["candidates"][0]["content"]) for frame in frames]


def _is_empty_text(part: dict[str, Any]) -> bool:
    return not part.get("text") and set(part) <= {"text", "thought", "thoughtSignature"}


def _gemini_cli_history(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parts = [
        part
        for content in contents
        for part in content.get("parts", [])
        if not part.get("thought") and not _is_empty_text(part)
    ]
    for part in parts:
        if "functionCall" in part:
            part.setdefault("thoughtSignature", _PLACEHOLDER)
            break
    return [{"role": "model", "parts": parts}]


def _relocated_signature_history(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop thought parts, keeping their signature on the first unsigned part (Antigravity)."""
    parts = [
        deepcopy(part)
        for content in contents
        for part in content.get("parts", [])
        if not part.get("thought") and not _is_empty_text(part)
    ]
    dropped = next(
        (
            part["thoughtSignature"]
            for content in contents
            for part in content.get("parts", [])
            if part.get("thought") and part.get("thoughtSignature")
        ),
        None,
    )
    unsigned = next((part for part in parts if "thoughtSignature" not in part), None)
    if dropped is not None and unsigned is not None:
        unsigned["thoughtSignature"] = dropped
    return [{"role": "model", "parts": parts}]


def _function_calls(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        part["functionCall"]
        for content in contents
        for part in content.get("parts", [])
        if "functionCall" in part
    ]


def _has_capsule(contents: list[dict[str, Any]]) -> bool:
    for content in contents:
        for part in content.get("parts", []):
            signature = part.get("thoughtSignature")
            if not isinstance(signature, str):
                continue
            try:
                if base64.b64decode(signature, validate=True).startswith(b"rmr"):
                    return True
            except (binascii.Error, ValueError):
                continue
    return False


@pytest.mark.parametrize(("client_style", "stream"), _CLIENTS)
@pytest.mark.parametrize("model_fixture", _FAMILIES)
def test_gemini_tool_loop_replays_client_history(
    request: pytest.FixtureRequest,
    client: httpx.Client,
    model_fixture: str,
    client_style: str,
    stream: bool,
) -> None:
    model: str = request.getfixturevalue(model_fixture)
    generation, frames = _first_turn(client, model, stream=stream)
    if stream:
        _assert_chat_history_valid(frames)
    contents = _model_contents(frames)
    calls = _function_calls(contents)
    if not calls:
        pytest.skip(f"{bare_model(model)} answered without calling get_weather")

    history = {
        "gemini-cli": _gemini_cli_history,
        "genai-chat": lambda contents: contents,
        "relocated-signature": _relocated_signature_history,
    }[client_style](contents)
    if _has_capsule(contents):
        # gemini-cli keeps only call signatures, so the capsule must ride on a call.
        assert _has_capsule(history), f"capsule lost from {client_style} history: {contents}"
    replay = {
        "contents": [
            {"role": "user", "parts": [{"text": _PROMPT}]},
            *history,
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            **({"id": call["id"]} if call.get("id") else {}),
                            "name": call["name"],
                            "response": {"temperature_c": 21, "condition": "sunny"},
                        }
                    }
                    for call in calls
                ],
            },
        ],
        "tools": _TOOLS,
        "generationConfig": generation,
    }
    status, final_frames, body = _post(client, model, replay, stream=stream)

    context = (
        f"{bare_model(model)} {client_style} {'stream' if stream else 'response'} "
        f"thinking={'thinkingConfig' in generation} capsule={_has_capsule(contents)}"
    )
    assert status == 200, f"{context}: turn two failed with {status}: {body[:2000]}"
    if stream:
        _assert_chat_history_valid(final_frames)
    final_parts = [
        part
        for frame in final_frames
        for candidate in frame.get("candidates", [])
        for part in (candidate.get("content") or {}).get("parts", [])
        if not part.get("thought")
    ]
    assert any(part.get("text") or "functionCall" in part for part in final_parts), (
        f"{context}: turn two returned no answer or call: {final_frames}"
    )


@pytest.mark.parametrize("level", ["HIGH", "XHIGH"])
@pytest.mark.parametrize("stream", [False, True], ids=["response", "stream"])
@pytest.mark.parametrize(
    "model_fixture",
    [
        pytest.param("gemini_replay_chat_model", id="copilot-chat-gemini"),
        pytest.param("responses_only_tool_model", id="copilot-responses-gpt"),
    ],
)
def test_gemini_thinking_level_is_accepted(
    request: pytest.FixtureRequest,
    client: httpx.Client,
    model_fixture: str,
    stream: bool,
    level: str,
) -> None:
    """Gemini 3 clients (Antigravity) send thinkingLevel instead of a budget."""
    model: str = request.getfixturevalue(model_fixture)
    payload = {
        "contents": [{"role": "user", "parts": [{"text": "What is 17 * 23? Reply briefly."}]}],
        "generationConfig": {
            "maxOutputTokens": 4096,
            "thinkingConfig": {"thinkingLevel": level, "includeThoughts": True},
        },
    }

    status, frames, body = _post(client, model, payload, stream=stream)

    assert status == 200, f"{bare_model(model)}: {status}: {body[:2000]}"
    if stream:
        _assert_chat_history_valid(frames)
    text = "".join(
        part.get("text", "")
        for frame in frames
        for candidate in frame.get("candidates", [])
        for part in (candidate.get("content") or {}).get("parts", [])
        if not part.get("thought")
    )
    assert "391" in text, frames


@pytest.mark.parametrize(
    "model_fixture",
    [
        pytest.param("gemini_replay_chat_model", id="copilot-chat-gemini"),
        pytest.param("responses_only_tool_model", id="copilot-responses-gpt"),
    ],
)
def test_gemini_text_turn_replays_relocated_signature(
    request: pytest.FixtureRequest,
    client: httpx.Client,
    model_fixture: str,
) -> None:
    """A text-only turn whose signature a client moved onto the answer text."""
    model: str = request.getfixturevalue(model_fixture)
    prompt = "Think it through, then answer briefly: what is 17 * 23?"
    first = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": _THINKING,
    }
    status, frames, body = _post(client, model, first, stream=True)
    assert status == 200, f"{bare_model(model)}: {status}: {body[:2000]}"
    history = _relocated_signature_history(_model_contents(frames))
    replay = {
        "contents": [
            {"role": "user", "parts": [{"text": prompt}]},
            *history,
            {"role": "user", "parts": [{"text": "Now add 9 to that. Reply briefly."}]},
        ],
        "generationConfig": _THINKING,
    }

    status, final_frames, body = _post(client, model, replay, stream=True)

    context = f"{bare_model(model)} capsule={_has_capsule(history)}"
    assert status == 200, f"{context}: turn two failed with {status}: {body[:2000]}"
    _assert_chat_history_valid(final_frames)
    text = "".join(
        part.get("text", "")
        for frame in final_frames
        for candidate in frame.get("candidates", [])
        for part in (candidate.get("content") or {}).get("parts", [])
        if not part.get("thought")
    )
    assert "400" in text, f"{context}: {final_frames}"
