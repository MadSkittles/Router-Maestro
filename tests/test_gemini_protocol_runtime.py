"""Focused Gemini semantic-runtime and streaming contracts."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping

import pytest

from router_maestro.protocols import (
    AnthropicMessagesRuntime,
    FileContent,
    FrozenJsonValue,
    GeminiRuntime,
    ImageContent,
    MessageRole,
    OpaqueState,
    OpaqueStateDecodeHook,
    OpaqueStateEncodeHook,
    OpenAIChatRuntime,
    OpenAIResponsesRuntime,
    ProtocolDecodeError,
    ProtocolRepresentabilityError,
    ReasoningConfig,
    ReasoningSummary,
    SemanticEvent,
    SemanticEventType,
    SemanticMessage,
    SemanticRequest,
    SemanticResponse,
    TerminalMetadata,
    TextContent,
    ToolCall,
    ToolResult,
    Usage,
    WireProtocol,
    semantic_request_to_legacy_chat,
    semantic_to_chat_request,
)

_MODEL = "gemini-example"


def _base64_signature(signature: str) -> str:
    return base64.b64encode(signature.encode("ascii")).decode("ascii")


def _request(*contents: dict, **overrides: object) -> dict:
    payload: dict = {
        "contents": list(contents) or [{"role": "user", "parts": [{"text": "hello"}]}],
    }
    payload.update(overrides)
    return payload


def _runtime(
    *,
    stream: bool = False,
    origin_provider: str | None = None,
    decode_opaque_state: OpaqueStateDecodeHook | None = None,
    encode_opaque_state: OpaqueStateEncodeHook | None = None,
) -> GeminiRuntime:
    return GeminiRuntime(
        default_model=_MODEL,
        stream=stream,
        origin_provider=origin_provider,
        decode_opaque_state=decode_opaque_state,
        encode_opaque_state=encode_opaque_state,
    )


@pytest.mark.parametrize("base64_encoded", [False, True])
def test_manifest_classifies_media_and_capsules_without_decoding(base64_encoded: bool) -> None:
    decode_calls = 0

    def decode_capsule(*_args, **_kwargs):
        nonlocal decode_calls
        decode_calls += 1
        raise AssertionError("inspect_request must not decrypt capsules")

    payload = _request(
        {
            "role": "user",
            "parts": [
                {"inlineData": {"mimeType": "image/png", "data": "AA=="}},
                {"fileData": {"mimeType": "application/pdf", "fileUri": "files/1"}},
            ],
        },
        {
            "role": "model",
            "parts": [
                {
                    "text": "trace",
                    "thought": True,
                    "thoughtSignature": (
                        _base64_signature("rmr1.key.payload")
                        if base64_encoded
                        else "rmr1.key.payload"
                    ),
                },
                {
                    "text": "future",
                    "thought": True,
                    "thoughtSignature": (
                        _base64_signature("rmr42.key.payload")
                        if base64_encoded
                        else "rmr42.key.payload"
                    ),
                },
                {
                    "text": "native",
                    "thought": True,
                    "thoughtSignature": "rmr2x.native",
                },
            ],
        },
        tools=[{"functionDeclarations": [{"name": "lookup"}]}],
        generationConfig={"thinkingConfig": {"includeThoughts": True}},
    )
    runtime = _runtime(stream=True, decode_opaque_state=decode_capsule)

    manifest = runtime.inspect_request(payload)

    assert manifest.model == _MODEL
    assert manifest.stream is True
    assert manifest.tools is True
    assert manifest.images is True
    assert manifest.files is True
    assert manifest.reasoning is True
    assert manifest.reasoning_capsules == ("rmr1.key.payload", "rmr42.key.payload")
    assert manifest.opaque_continuation is True
    assert decode_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "path"),
    [
        (_request(unknown=True), "unknown"),
        (
            _request({"role": "user", "parts": [{"text": "hello", "future": True}]}),
            "contents[0].parts[0].future",
        ),
        (
            _request(generationConfig={"future": True}),
            "generationConfig.future",
        ),
        (
            _request(tools=[{"functionDeclarations": [{"name": "lookup", "future": True}]}]),
            "tools[0].functionDeclarations[0].future",
        ),
        (
            _request(toolConfig={"functionCallingConfig": {"mode": "AUTO", "future": True}}),
            "toolConfig.functionCallingConfig.future",
        ),
    ],
)
async def test_unknown_request_fields_fail_closed(payload: dict, path: str) -> None:
    with pytest.raises(ProtocolDecodeError) as raised:
        await _runtime().decode_request(payload)

    assert raised.value.path == path


@pytest.mark.asyncio
async def test_missing_function_response_id_binds_one_prior_matching_call() -> None:
    semantic = await _runtime().decode_request(
        _request(
            {
                "role": "model",
                "parts": [{"functionCall": {"name": "lookup", "args": {"q": 1}}}],
            },
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "lookup", "response": {"value": 2}}}],
            },
        )
    )

    call_message = semantic.input[0]
    result_message = semantic.input[1]
    assert isinstance(call_message, SemanticMessage)
    assert isinstance(result_message, SemanticMessage)
    call = call_message.content[0]
    result = result_message.content[0]
    assert isinstance(call, ToolCall)
    assert isinstance(result, ToolResult)
    assert call.call_id == "gemini-call-0-0"
    assert result.call_id == call.call_id
    assert result.structured_content == {"value": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_id", [None, "call_1", "fc_literal_call_id"])
async def test_function_call_id_maps_only_to_call_result_correlation(
    explicit_id: str | None,
) -> None:
    id_field = {"id": explicit_id} if explicit_id is not None else {}
    payload = _request(
        {
            "role": "model",
            "parts": [{"functionCall": {**id_field, "name": "lookup", "args": {"q": 1}}}],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {**id_field, "name": "lookup", "response": {"value": 2}}}
            ],
        },
    )
    runtime = _runtime()

    semantic = await runtime.decode_request(payload)

    call_message = semantic.input[0]
    result_message = semantic.input[1]
    assert isinstance(call_message, SemanticMessage)
    assert isinstance(result_message, SemanticMessage)
    call = call_message.content[0]
    result = result_message.content[0]
    expected_id = explicit_id or "gemini-call-0-0"
    assert isinstance(call, ToolCall)
    assert isinstance(result, ToolResult)
    assert call.call_id == result.call_id == expected_id
    assert call.item_id is None
    assert result.item_id is None

    gemini = await runtime.encode_request(semantic)
    assert gemini["contents"][0]["parts"][0]["functionCall"]["id"] == expected_id
    assert gemini["contents"][1]["parts"][0]["functionResponse"]["id"] == expected_id
    chat = await OpenAIChatRuntime().encode_request(semantic)
    assert chat["messages"][0]["tool_calls"][0]["id"] == expected_id
    assert chat["messages"][1]["tool_call_id"] == expected_id
    # The functionResponse name is implied by the matched call, so the complete
    # tool loop must remain representable on transports without message names.
    responses = await OpenAIResponsesRuntime().encode_request(semantic)
    function_call = next(item for item in responses["input"] if item["type"] == "function_call")
    assert function_call["call_id"] == expected_id
    assert "id" not in function_call
    function_output = next(
        item for item in responses["input"] if item["type"] == "function_call_output"
    )
    assert function_output["call_id"] == expected_id
    assert json.loads(function_output["output"]) == {"value": 2}
    anthropic = await AnthropicMessagesRuntime().encode_request(
        SemanticRequest(model=semantic.model, input=semantic.input, max_output_tokens=64)
    )
    assert anthropic["messages"][0]["content"][0]["id"] == expected_id
    tool_result = anthropic["messages"][1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == expected_id


@pytest.mark.asyncio
async def test_function_response_media_round_trips_and_stays_in_native_tool_outputs() -> None:
    call = {"name": "read_file", "id": "read"}
    output = {"output": {"$ref": "chart.png"}, "value": [2, 3]}
    result = {
        "functionResponse": {
            **call,
            "response": output,
            "parts": [
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "displayName": "chart.png",
                        "data": "AA==",
                    },
                    "mediaResolution": {"level": "MEDIA_RESOLUTION_LOW"},
                },
                {"inlineData": {"mimeType": "image/jpeg", "data": "AQ=="}},
            ],
        },
        "mediaResolution": {"level": "MEDIA_RESOLUTION_HIGH"},
    }
    payload = _request(
        {"role": "model", "parts": [{"functionCall": call}]},
        {"role": "user", "parts": [result]},
        generationConfig={"maxOutputTokens": 64},
    )
    runtime = _runtime()
    assert runtime.inspect_request(payload).images
    semantic = await runtime.decode_request(payload)
    message = semantic.input[1]
    assert isinstance(message, SemanticMessage)
    tool = message.content[0]
    assert isinstance(tool, ToolResult)
    assert tool.call_id == call["id"]
    assert len(tool.content) == 2
    assert (await runtime.encode_request(semantic))["contents"][1]["parts"] == [result]

    responses = await OpenAIResponsesRuntime().encode_request(semantic)
    item = responses["input"][-1]
    assert (item["type"], item["call_id"]) == ("function_call_output", "read")
    assert json.loads(item["output"][0]["text"]) == output
    assert json.loads(item["output"][1]["text"]) == {"displayName": "chart.png"}
    assert item["output"][2:] == [
        {"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "low"},
        {"type": "input_image", "image_url": "data:image/jpeg;base64,AQ==", "detail": "high"},
    ]

    messages = await AnthropicMessagesRuntime().encode_request(semantic)
    block = messages["messages"][-1]["content"][0]
    assert (block["type"], block["tool_use_id"]) == ("tool_result", "read")
    assert json.loads(block["content"][0]["text"]) == output
    assert json.loads(block["content"][1]["text"]) == {"displayName": "chart.png"}
    assert [b["source"] for b in block["content"][2:]] == [
        {"type": "base64", "media_type": "image/png", "data": "AA=="},
        {"type": "base64", "media_type": "image/jpeg", "data": "AQ=="},
    ]


@pytest.mark.asyncio
async def test_parallel_response_images_stay_correlated_and_precede_the_next_turn() -> None:
    calls = [{"name": "read_file", "id": key} for key in ("one", "two")]
    results = [
        {
            "role": "model",
            "parts": [
                {
                    "functionResponse": {
                        **call,
                        "response": {"output": call["id"]},
                        "parts": [
                            {
                                "inlineData": {"mimeType": "image/png", "data": data},
                                "mediaResolution": {"level": f"MEDIA_RESOLUTION_{level}"},
                            }
                        ],
                    }
                }
            ],
        }
        for call, data, level in [(calls[1], "AA==", "MEDIUM"), (calls[0], "AQ==", "ULTRA_HIGH")]
    ]
    request = _request(
        {"role": "model", "parts": [{"functionCall": call} for call in calls]},
        *results,
        {"role": "model", "parts": [{"text": "done"}]},
        {"role": "user", "parts": [{"text": "continue"}]},
    )
    semantic = await _runtime().decode_request(request)
    messages = (await OpenAIChatRuntime().encode_request(semantic))["messages"]
    assert [m["role"] for m in messages] == [
        "assistant",
        "tool",
        "tool",
        "user",
        "assistant",
        "user",
    ]
    assert [m["tool_call_id"] for m in messages[1:3]] == ["two", "one"]
    blocks = messages[3]["content"]
    assert [json.loads(b["text"]) for b in blocks[::2]] == [
        {"tool_call_id": "two"},
        {"tool_call_id": "one"},
    ]
    assert [b["image_url"] for b in blocks[1::2]] == [
        {"url": "data:image/png;base64,AA==", "detail": "auto"},
        {"url": "data:image/png;base64,AQ==", "detail": "high"},
    ]
    for bridge in (semantic_request_to_legacy_chat, semantic_to_chat_request):
        assert bridge(semantic).messages[3].content == blocks


@pytest.mark.asyncio
async def test_function_response_file_reference_is_not_silently_discarded() -> None:
    file = {"fileUri": "files/report", "mimeType": "application/pdf", "displayName": "report.pdf"}
    result = {
        "name": "read_file",
        "id": "read",
        "response": {"output": {"$ref": "report.pdf"}},
        "parts": [{"fileData": file}],
    }
    payload = _request({"role": "user", "parts": [{"functionResponse": result}]})
    runtime = _runtime()
    assert runtime.inspect_request(payload).files
    semantic = await runtime.decode_request(payload)
    assert (await runtime.encode_request(semantic))["contents"] == payload["contents"]
    with pytest.raises(ProtocolRepresentabilityError):
        await OpenAIChatRuntime().encode_request(semantic)


@pytest.mark.asyncio
@pytest.mark.parametrize("parts", [None, []])
async def test_empty_function_response_parts_keep_the_original_tool_result(parts) -> None:
    payload = _request(
        {"role": "model", "parts": [{"functionCall": {"name": "read_file"}}]},
        {
            "role": "model",
            "parts": [
                {
                    "functionResponse": {
                        "name": "read_file",
                        "response": {"value": 2},
                        "parts": parts,
                    }
                }
            ],
        },
    )
    semantic = await _runtime().decode_request(payload)
    chat = await OpenAIChatRuntime().encode_request(semantic)
    assert chat["messages"][1:] == [
        {"role": "tool", "content": '{"value": 2}', "tool_call_id": "gemini-call-0-0"}
    ]


@pytest.mark.asyncio
async def test_failed_tool_with_image_preserves_error_and_media() -> None:
    call = {"id": "capture", "name": "read_file"}
    output = {"error": {"message": "partial result"}}
    result = {
        **call,
        "response": output,
        "parts": [{"inlineData": {"data": "AA==", "mimeType": "image/png"}}],
    }
    request = await _runtime().decode_request(
        _request(
            {"role": "model", "parts": [{"functionCall": call}]},
            {"role": "model", "parts": [{"functionResponse": result}]},
            generationConfig={"maxOutputTokens": 64},
        )
    )
    chat = (await OpenAIChatRuntime().encode_request(request))["messages"]
    envelope = json.loads(chat[1]["content"])
    assert envelope["is_error"] is True and json.loads(envelope["output"]) == output
    assert chat[2]["content"][0]["image_url"]["url"] == "data:image/png;base64,AA=="
    messages = await AnthropicMessagesRuntime().encode_request(request)
    block = messages["messages"][-1]["content"][0]
    assert block["is_error"] is True and block["content"][1]["type"] == "image"
    with pytest.raises(ProtocolRepresentabilityError, match="multi-block tool output"):
        await OpenAIResponsesRuntime().encode_request(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parts", "suffix"),
    [
        ({"inlineData": {}}, ""),
        ([1], "[0]"),
        ([{}], "[0]"),
        ([{"text": "unsupported"}], "[0].text"),
        ([{"inlineData": {}, "fileData": {}}], "[0]"),
        ([{"inlineData": {"data": "AA=="}}], "[0].inlineData.mimeType"),
        ([{"fileData": {"fileUri": 1}}], "[0].fileData.fileUri"),
        ([{"inlineData": {"future": True}}], "[0].inlineData.future"),
        ([{"fileData": {}, "thoughtSignature": "x"}], "[0].thoughtSignature"),
        (
            [{"fileData": {"fileUri": "files/1"}, "mediaResolution": {"level": "future"}}],
            "[0].mediaResolution.level",
        ),
    ],
)
async def test_function_response_parts_validate_nested_media_paths(parts, suffix) -> None:
    response = {"id": "read", "name": "read_file", "response": {}, "parts": parts}
    with pytest.raises(ProtocolDecodeError) as raised:
        await _runtime().decode_request(
            _request({"role": "model", "parts": [{"functionResponse": response}]})
        )
    assert raised.value.path == "contents[0].parts[0].functionResponse.parts" + suffix


@pytest.mark.asyncio
async def test_unmatched_function_response_keeps_its_name_for_gemini_replay() -> None:
    payload = _request(
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "call_1", "name": "lookup", "response": {"value": 2}}}
            ],
        }
    )
    runtime = _runtime()

    semantic = await runtime.decode_request(payload)

    result_message = semantic.input[0]
    assert isinstance(result_message, SemanticMessage)
    assert result_message.role is MessageRole.TOOL
    # Without a matching call in this request, the name is not derivable.
    assert result_message.name == "lookup"
    assert (await runtime.encode_request(semantic))["contents"] == payload["contents"]


@pytest.mark.asyncio
async def test_parallel_function_call_ids_preserve_out_of_order_results() -> None:
    calls = [{"id": f"call_{index}", "name": "lookup", "args": {"q": index}} for index in range(2)]
    results = [
        {"id": call["id"], "name": "lookup", "response": {"value": call["args"]["q"]}}
        for call in reversed(calls)
    ]
    semantic = await _runtime().decode_request(
        _request(
            {"role": "model", "parts": [{"functionCall": call} for call in calls]},
            {"role": "user", "parts": [{"functionResponse": result} for result in results]},
        )
    )

    chat = await OpenAIChatRuntime().encode_request(semantic)

    assert [call["id"] for call in chat["messages"][0]["tool_calls"]] == ["call_0", "call_1"]
    assert [result["tool_call_id"] for result in chat["messages"][1:]] == ["call_1", "call_0"]
    assert [json.loads(result["content"]) for result in chat["messages"][1:]] == [
        {"value": 1},
        {"value": 0},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("item_id", ["call_1", "fc_responses_item"])
async def test_chat_still_rejects_responses_tool_item_ids(item_id: str) -> None:
    semantic = await OpenAIResponsesRuntime().decode_request(
        {
            "model": _MODEL,
            "input": [
                {
                    "type": "function_call",
                    "id": item_id,
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "{}",
                }
            ],
        }
    )

    call = semantic.input[0]
    assert isinstance(call, ToolCall)
    assert call.item_id == item_id
    assert call.call_id == "call_1"
    with pytest.raises(ProtocolRepresentabilityError, match="Chat tool calls lack item IDs"):
        await OpenAIChatRuntime().encode_request(semantic)


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_count", [0, 2])
async def test_missing_function_response_id_rejects_ambiguous_history(
    prior_count: int,
) -> None:
    contents = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"name": "lookup", "args": {"q": index}}}
                for index in range(prior_count)
            ],
        },
        {
            "role": "user",
            "parts": [{"functionResponse": {"name": "lookup", "response": {"value": 2}}}],
        },
    ]

    with pytest.raises(ProtocolDecodeError, match=f"found {prior_count}") as raised:
        await _runtime().decode_request(_request(*contents))

    assert raised.value.path == "contents[1].parts[0].functionResponse.id"


@pytest.mark.asyncio
async def test_function_responses_consume_prior_calls() -> None:
    payload = _request(
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "call-1", "name": "lookup", "args": {}}},
                {"functionCall": {"id": "call-2", "name": "lookup", "args": {}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call-1",
                        "name": "lookup",
                        "response": {"value": 1},
                    }
                },
                {
                    "functionResponse": {
                        "name": "lookup",
                        "response": {"value": 2},
                    }
                },
            ],
        },
    )

    semantic = await _runtime().decode_request(payload)

    first_result = semantic.input[1]
    second_result = semantic.input[2]
    assert isinstance(first_result, SemanticMessage)
    assert isinstance(second_result, SemanticMessage)
    assert isinstance(first_result.content[0], ToolResult)
    assert isinstance(second_result.content[0], ToolResult)
    assert first_result.content[0].call_id == "call-1"
    assert second_result.content[0].call_id == "call-2"


@pytest.mark.asyncio
async def test_function_response_cannot_reuse_consumed_implicit_call() -> None:
    payload = _request(
        {
            "role": "model",
            "parts": [{"functionCall": {"name": "lookup", "args": {}}}],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "lookup", "response": {"value": 1}}},
                {"functionResponse": {"name": "lookup", "response": {"value": 2}}},
            ],
        },
    )

    with pytest.raises(ProtocolDecodeError, match="found 0") as raised:
        await _runtime().decode_request(payload)

    assert raised.value.path == "contents[1].parts[1].functionResponse.id"


@pytest.mark.asyncio
@pytest.mark.parametrize("candidate_count", [0, 2])
async def test_candidate_count_other_than_one_is_rejected(candidate_count: int) -> None:
    payload = _request(generationConfig={"candidateCount": candidate_count})

    with pytest.raises(ProtocolDecodeError, match="must equal 1") as raised:
        await _runtime().decode_request(payload)

    assert raised.value.path == "generationConfig.candidateCount"


@pytest.mark.asyncio
async def test_single_candidate_is_representable_in_all_upstream_transports() -> None:
    semantic = await _runtime().decode_request(
        _request(generationConfig={"candidateCount": 1, "maxOutputTokens": 64})
    )

    anthropic = await AnthropicMessagesRuntime().encode_request(semantic)
    chat = await OpenAIChatRuntime().encode_request(semantic)
    responses = await OpenAIResponsesRuntime().encode_request(semantic)

    assert "candidate_count" not in anthropic
    assert "candidate_count" not in chat
    assert "candidate_count" not in responses


@pytest.mark.asyncio
async def test_validated_tool_mode_is_rejected_at_exact_path() -> None:
    payload = _request(toolConfig={"functionCallingConfig": {"mode": "VALIDATED"}})

    with pytest.raises(ProtocolDecodeError, match="no exact cross-protocol mapping") as raised:
        await _runtime().decode_request(payload)

    assert raised.value.path == "toolConfig.functionCallingConfig.mode"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thinking", "expected"),
    [
        ({"thinkingLevel": "high"}, ReasoningConfig(effort="high")),
        ({"thinkingLevel": "LOW"}, ReasoningConfig(effort="low")),
        ({"thinkingLevel": "minimal"}, ReasoningConfig(effort="minimal")),
        # google-genai ThinkingLevel also defines XHIGH.
        ({"thinkingLevel": "XHIGH"}, ReasoningConfig(effort="xhigh")),
        (
            {"thinkingLevel": "medium", "includeThoughts": True},
            ReasoningConfig(enabled=True, effort="medium"),
        ),
        ({"thinkingLevel": "THINKING_LEVEL_UNSPECIFIED"}, ReasoningConfig()),
    ],
)
async def test_thinking_level_maps_to_reasoning_effort(
    thinking: dict, expected: ReasoningConfig
) -> None:
    payload = _request(generationConfig={"thinkingConfig": thinking})
    runtime = _runtime()

    semantic = await runtime.decode_request(payload)

    assert semantic.reasoning == expected
    if expected.effort is None:
        return
    # Gemini 3 clients (Antigravity) send a level; every transport has a tier for it.
    chat = await OpenAIChatRuntime().encode_request(semantic)
    assert chat["reasoning_effort"] == expected.effort
    responses = await OpenAIResponsesRuntime().encode_request(semantic)
    assert responses["reasoning"]["effort"] == expected.effort
    gemini = await runtime.encode_request(semantic)
    assert gemini["generationConfig"]["thinkingConfig"]["thinkingLevel"] == expected.effort


@pytest.mark.asyncio
async def test_router_effort_beyond_gemini_levels_is_accepted_but_not_reencoded() -> None:
    payload = _request(generationConfig={"thinkingConfig": {"thinkingLevel": "MAX"}})
    runtime = _runtime()

    semantic = await runtime.decode_request(payload)

    # Every Router-Maestro effort tier is accepted, so a future Gemini level that
    # matches one does not fail; Gemini itself has no MAX level to encode.
    assert semantic.reasoning == ReasoningConfig(effort="max")
    assert (await OpenAIResponsesRuntime().encode_request(semantic))["reasoning"] == {
        "effort": "max"
    }
    with pytest.raises(ProtocolRepresentabilityError, match="thinking level"):
        await runtime.encode_request(semantic)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thinking", "path"),
    [
        (
            {"thinkingLevel": "high", "thinkingBudget": 1024},
            "generationConfig.thinkingConfig",
        ),
        ({"thinkingLevel": "extreme"}, "generationConfig.thinkingConfig.thinkingLevel"),
        ({"thinkingLevel": 3}, "generationConfig.thinkingConfig.thinkingLevel"),
    ],
)
async def test_invalid_thinking_level_fails_at_exact_path(thinking: dict, path: str) -> None:
    with pytest.raises(ProtocolDecodeError) as raised:
        await _runtime().decode_request(_request(generationConfig={"thinkingConfig": thinking}))

    assert raised.value.path == path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "path"),
    [
        ({"safetySettings": []}, "safetySettings"),
        ({"cachedContent": "cachedContents/1"}, "cachedContent"),
        ({"tools": [{"googleSearch": {}}]}, "tools[0].googleSearch"),
    ],
)
async def test_nonportable_gemini_features_fail_closed(overrides: dict, path: str) -> None:
    with pytest.raises(ProtocolDecodeError) as raised:
        await _runtime().decode_request(_request(**overrides))

    assert raised.value.path == path


@pytest.mark.asyncio
async def test_function_call_arguments_must_be_an_object() -> None:
    payload = _request(
        {
            "role": "model",
            "parts": [{"functionCall": {"name": "lookup", "args": "invalid"}}],
        }
    )

    with pytest.raises(ProtocolDecodeError) as raised:
        await _runtime().decode_request(payload)

    assert raised.value.path == "contents[0].parts[0].functionCall.args"


@pytest.mark.asyncio
async def test_inline_image_projects_to_data_url_for_openai_transports() -> None:
    semantic = await _runtime().decode_request(
        _request(
            {
                "role": "user",
                "parts": [{"inlineData": {"mimeType": "image/png", "data": "AA=="}}],
            }
        )
    )

    chat = await OpenAIChatRuntime().encode_request(semantic)
    responses = await OpenAIResponsesRuntime().encode_request(semantic)

    assert chat["messages"][0]["content"][0]["image_url"]["url"] == ("data:image/png;base64,AA==")
    assert responses["input"][0]["content"][0]["image_url"] == ("data:image/png;base64,AA==")


@pytest.mark.asyncio
async def test_non_image_inline_data_is_not_representable_in_openai_transports() -> None:
    semantic = await _runtime().decode_request(
        _request(
            {
                "role": "user",
                "parts": [{"inlineData": {"mimeType": "audio/wav", "data": "AA=="}}],
            }
        )
    )

    with pytest.raises(ProtocolRepresentabilityError):
        await OpenAIChatRuntime().encode_request(semantic)
    with pytest.raises(ProtocolRepresentabilityError):
        await OpenAIResponsesRuntime().encode_request(semantic)


@pytest.mark.asyncio
async def test_request_round_trip_preserves_media_tools_and_structured_output() -> None:
    payload = _request(
        {
            "role": "user",
            "parts": [
                {"inlineData": {"mimeType": "image/png", "data": "AA=="}},
                {
                    "fileData": {
                        "mimeType": "application/pdf",
                        "fileUri": "files/report",
                        "displayName": "report.pdf",
                    }
                },
            ],
        },
        tools=[
            {
                "functionDeclarations": [
                    {
                        "name": "lookup",
                        "description": "Lookup",
                        "parametersJsonSchema": {
                            "type": "OBJECT",
                            "properties": {"q": {"type": "STRING"}},
                        },
                    }
                ]
            }
        ],
        toolConfig={"functionCallingConfig": {"mode": "ANY"}},
        generationConfig={
            "maxOutputTokens": 64,
            "responseMimeType": "application/json",
            "responseJsonSchema": {
                "type": "OBJECT",
                "properties": {"answer": {"type": "STRING"}},
            },
            "thinkingConfig": {"thinkingBudget": -1, "includeThoughts": True},
        },
    )
    runtime = _runtime()

    semantic = await runtime.decode_request(payload)

    message = semantic.input[0]
    assert isinstance(message, SemanticMessage)
    assert isinstance(message.content[0], ImageContent)
    assert isinstance(message.content[1], FileContent)
    assert semantic.structured_output == {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
        },
    }
    assert semantic.reasoning is not None
    assert semantic.reasoning.effort == "adaptive"
    encoded = await runtime.encode_request(semantic)
    assert encoded["contents"] == payload["contents"]
    assert encoded["tools"][0]["functionDeclarations"][0]["name"] == "lookup"
    assert encoded["generationConfig"]["responseJsonSchema"] == {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "signature",
    [
        "rmr1.bad.value",
        "rmr2.bad.value",
        _base64_signature("rmr1.bad.value"),
        _base64_signature("rmr2.bad.value"),
    ],
)
async def test_capsule_requires_context_and_decoder_errors_are_sanitized(
    signature: str,
) -> None:
    payload = _request(
        {
            "role": "model",
            "parts": [{"text": "trace", "thought": True, "thoughtSignature": signature}],
        }
    )

    with pytest.raises(ProtocolDecodeError, match="requires decoder context"):
        await _runtime().decode_request(payload)

    def reject_capsule(*_args, **_kwargs):
        raise ValueError("provider-secret")

    with pytest.raises(ProtocolDecodeError) as raised:
        await _runtime(decode_opaque_state=reject_capsule).decode_request(payload)

    assert "invalid Router-Maestro reasoning capsule" in str(raised.value)
    assert "provider-secret" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_call", [False, True])
@pytest.mark.parametrize(
    "origin_protocol", [WireProtocol.OPENAI_RESPONSES, WireProtocol.OPENAI_CHAT]
)
async def test_foreign_reasoning_uses_base64_capsule_and_replays(
    tool_call: bool, origin_protocol: WireProtocol
) -> None:
    state = OpaqueState(
        origin_protocol=origin_protocol,
        origin_provider="github-copilot",
        origin_model=_MODEL,
        item_id="rs_1",
        blob="encrypted",
        origin_binding="copilot-responses",
    )
    request = SemanticRequest(
        model=_MODEL,
        input=(
            SemanticMessage(
                role=MessageRole.ASSISTANT,
                content=(
                    ToolCall("call_1", "lookup", {"q": 1}, opaque_state=state)
                    if tool_call
                    else ReasoningSummary("trace", opaque_state=state),
                ),
            ),
        ),
    )

    with pytest.raises(ProtocolRepresentabilityError, match="capsule encoder context"):
        await _runtime().encode_request(request)

    calls = []

    def encode_capsule(
        state: OpaqueState,
        *,
        protocol: WireProtocol,
        model: str,
        item_id: str,
    ) -> str:
        calls.append((state, protocol, model, item_id))
        return "rmr1.key.payload"

    encoded = await _runtime(encode_opaque_state=encode_capsule).encode_request(request)

    assert encoded["contents"][0]["parts"][0]["thoughtSignature"] == _base64_signature(
        "rmr1.key.payload"
    )
    assert calls == [(state, WireProtocol.GEMINI, _MODEL, "rs_1")]

    def decode_capsule(value: str, **_kwargs) -> OpaqueState:
        assert value == "rmr1.key.payload"
        return state

    runtime = _runtime(decode_opaque_state=decode_capsule)
    assert runtime.inspect_request(encoded).reasoning_capsules == ("rmr1.key.payload",)
    replay = await runtime.decode_request(encoded)
    replay_message = replay.input[0]
    assert isinstance(replay_message, SemanticMessage)
    # A capsule on a functionCall is the reasoning state of that step, so it is
    # restored as reasoning that foreign targets can carry, not as tool state.
    assert replay_message.content == (
        (ReasoningSummary("", opaque_state=state), ToolCall("call_1", "lookup", {"q": 1}))
        if tool_call
        else (ReasoningSummary("trace", opaque_state=state),)
    )


def test_manifest_ignores_signature_shaped_tool_payload_values() -> None:
    nested_capsule = _base64_signature("rmr1.other-model.payload")
    payload = _request(
        {"role": "user", "parts": [{"text": "inspect this transcript"}]},
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {
                        "id": "call_1",
                        "name": "replay",
                        "args": {"thoughtSignature": nested_capsule},
                    }
                }
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call_1",
                        "name": "replay",
                        "response": {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {
                                                "text": "copied",
                                                "thought": True,
                                                "thoughtSignature": nested_capsule,
                                            }
                                        ]
                                    }
                                }
                            ],
                            "native": {"thoughtSignature": "native-signature"},
                        },
                    }
                }
            ],
        },
    )

    manifest = _runtime().inspect_request(payload)

    # Only part-level signatures are decoded; tool payloads are opaque user data.
    assert manifest.reasoning_capsules == ()
    assert manifest.opaque_continuation is False


def _reencoded_signatures(capsule: str) -> list[str]:
    padded = _base64_signature(capsule)
    unpadded = padded.rstrip("=")
    assert unpadded != padded, "fixture must need Base64 padding"
    wrapped = "\n".join(padded[offset : offset + 8] for offset in range(0, len(padded), 8))
    return [unpadded, wrapped, f" {padded}\r\n"]


@pytest.mark.parametrize("signature", _reencoded_signatures("rmr1.key.payload"))
def test_manifest_recognizes_reencoded_base64_capsules(signature: str) -> None:
    payload = _request(
        {
            "role": "model",
            "parts": [{"text": "trace", "thought": True, "thoughtSignature": signature}],
        }
    )

    manifest = _runtime().inspect_request(payload)

    assert manifest.reasoning_capsules == ("rmr1.key.payload",)


@pytest.mark.asyncio
@pytest.mark.parametrize("signature", _reencoded_signatures("rmr1.key.payload"))
async def test_decode_unwraps_reencoded_base64_capsules(signature: str) -> None:
    state = OpaqueState(
        origin_protocol=WireProtocol.OPENAI_RESPONSES,
        origin_provider="github-copilot",
        origin_model=_MODEL,
        item_id="rs_1",
        blob="encrypted",
        origin_binding="copilot-responses",
    )
    decoded: list[str] = []

    def decode_capsule(value: str, **_kwargs) -> OpaqueState:
        decoded.append(value)
        return state

    semantic = await _runtime(decode_opaque_state=decode_capsule).decode_request(
        _request(
            {
                "role": "model",
                "parts": [{"text": "trace", "thought": True, "thoughtSignature": signature}],
            }
        )
    )

    message = semantic.input[0]
    assert isinstance(message, SemanticMessage)
    assert message.content == (ReasoningSummary("trace", opaque_state=state),)
    assert decoded == ["rmr1.key.payload"]


def _foreign_state(item_id: str = "rs_1") -> OpaqueState:
    return OpaqueState(
        origin_protocol=WireProtocol.OPENAI_CHAT,
        origin_provider="github-copilot",
        origin_model=_MODEL,
        item_id=item_id,
        blob="opaque-chat-state",
        origin_binding="copilot-openai-chat",
    )


def _capsule_decoder(states: Mapping[str, OpaqueState]) -> OpaqueStateDecodeHook:
    def decode_capsule(value: str, **_kwargs) -> OpaqueState:
        return states[value]

    return decode_capsule


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "placeholder",
    [
        "skip_thought_signature_validator",
        "context_engineering_is_the_way_to_go",
        base64.b64encode(b"skip_thought_signature_validator").decode("ascii"),
        base64.b64encode(b"context_engineering_is_the_way_to_go").decode("ascii").rstrip("="),
    ],
)
async def test_placeholder_signatures_carry_no_opaque_state(placeholder: str) -> None:
    payload = _request(
        {"role": "user", "parts": [{"text": "hello"}]},
        {
            "role": "model",
            "parts": [
                {"text": "ack", "thought": True, "thoughtSignature": placeholder},
                {
                    "functionCall": {"id": "call_1", "name": "lookup", "args": {}},
                    "thoughtSignature": placeholder,
                },
            ],
        },
    )
    runtime = _runtime()

    manifest = runtime.inspect_request(payload)
    semantic = await runtime.decode_request(payload)

    # Google documents these values as validator bypasses, not provider state.
    assert manifest.reasoning_capsules == ()
    assert manifest.opaque_continuation is False
    assert semantic.input[1] == SemanticMessage(
        role=MessageRole.ASSISTANT,
        content=(ReasoningSummary("ack"), ToolCall("call_1", "lookup", {})),
    )
    chat = await OpenAIChatRuntime().encode_request(semantic)
    assert chat["messages"][1]["tool_calls"][0]["id"] == "call_1"


@pytest.mark.asyncio
async def test_streamed_model_turn_replays_as_one_message_with_one_reasoning_state() -> None:
    state = _foreign_state()
    capsule = _base64_signature("rmr1.key.payload")
    # google-genai chat sessions replay one model content per streamed chunk.
    payload = _request(
        {"role": "user", "parts": [{"text": "hello"}]},
        {"role": "model", "parts": [{"text": "first ", "thought": True}]},
        {"role": "model", "parts": [{"text": "second", "thought": True}]},
        {"role": "model", "parts": [{"text": "", "thought": True, "thoughtSignature": capsule}]},
        {"role": "model", "parts": [{"text": "Let me check."}]},
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {"id": "call_1", "name": "lookup", "args": {"q": 1}},
                    "thoughtSignature": capsule,
                },
                {"functionCall": {"id": "call_2", "name": "lookup", "args": {"q": 2}}},
            ],
        },
        {"role": "model", "parts": [{"text": ""}]},
    )

    semantic = await _runtime(
        decode_opaque_state=_capsule_decoder({"rmr1.key.payload": state})
    ).decode_request(payload)

    assert semantic.input[1:] == (
        SemanticMessage(
            role=MessageRole.ASSISTANT,
            content=(
                ReasoningSummary("first second", opaque_state=state),
                TextContent("Let me check."),
                ToolCall("call_1", "lookup", {"q": 1}),
                ToolCall("call_2", "lookup", {"q": 2}),
            ),
        ),
    )


@pytest.mark.asyncio
async def test_function_call_capsule_restores_reasoning_when_thoughts_were_dropped() -> None:
    state = _foreign_state()
    payload = _request(
        {"role": "user", "parts": [{"text": "hello"}]},
        {
            "role": "model",
            "parts": [
                {"text": "Let me check."},
                {
                    "functionCall": {"id": "call_1", "name": "lookup", "args": {}},
                    "thoughtSignature": _base64_signature("rmr1.key.payload"),
                },
            ],
        },
    )

    semantic = await _runtime(
        decode_opaque_state=_capsule_decoder({"rmr1.key.payload": state})
    ).decode_request(payload)

    assert semantic.input[1] == SemanticMessage(
        role=MessageRole.ASSISTANT,
        content=(
            TextContent("Let me check."),
            ReasoningSummary("", opaque_state=state),
            ToolCall("call_1", "lookup", {}),
        ),
    )


@pytest.mark.asyncio
async def test_text_part_signature_restores_reasoning_state() -> None:
    state = _foreign_state()
    capsule = _base64_signature("rmr1.key.payload")
    # Gemini 3 puts a turn's signature on its last part when there is no
    # functionCall, and clients that drop thought parts may move it onto text.
    payload = _request(
        {"role": "user", "parts": [{"text": "hello"}]},
        {"role": "model", "parts": [{"text": "answer", "thoughtSignature": capsule}]},
        {"role": "user", "parts": [{"text": "again"}]},
    )
    runtime = _runtime(decode_opaque_state=_capsule_decoder({"rmr1.key.payload": state}))

    assert runtime.inspect_request(payload).reasoning_capsules == ("rmr1.key.payload",)
    semantic = await runtime.decode_request(payload)

    assert semantic.input[1] == SemanticMessage(
        role=MessageRole.ASSISTANT,
        content=(ReasoningSummary("", opaque_state=state), TextContent("answer")),
    )


@pytest.mark.asyncio
async def test_text_part_signature_duplicate_and_placeholder_carry_one_state() -> None:
    state = _foreign_state()
    capsule = _base64_signature("rmr1.key.payload")
    payload = _request(
        {"role": "user", "parts": [{"text": "hello"}]},
        {
            "role": "model",
            "parts": [
                {"text": "plan", "thought": True, "thoughtSignature": capsule},
                {"text": "answer", "thought": False, "thoughtSignature": capsule},
                {"text": "more", "thoughtSignature": "skip_thought_signature_validator"},
            ],
        },
    )

    semantic = await _runtime(
        decode_opaque_state=_capsule_decoder({"rmr1.key.payload": state})
    ).decode_request(payload)

    assert semantic.input[1] == SemanticMessage(
        role=MessageRole.ASSISTANT,
        content=(
            ReasoningSummary("plan", opaque_state=state),
            TextContent("answer"),
            TextContent("more"),
        ),
    )


@pytest.mark.asyncio
async def test_function_responses_in_a_model_content_are_tool_results() -> None:
    # Antigravity sends tool results as a role "model" content, which Gemini accepts.
    payload = _request(
        {"role": "user", "parts": [{"text": "hello"}]},
        {
            "role": "model",
            "parts": [
                {"text": "plan", "thought": True},
                {"functionCall": {"id": "call_1", "name": "run_command", "args": {}}},
                {"functionCall": {"id": "call_2", "name": "read_file", "args": {}}},
            ],
        },
        {
            "role": "model",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call_1",
                        "name": "run_command",
                        "response": {"output": "notes.txt"},
                    }
                },
                {
                    "functionResponse": {
                        "id": "call_2",
                        "name": "read_file",
                        "response": {"output": "42"},
                    }
                },
            ],
        },
    )

    semantic = await _runtime().decode_request(payload)

    assert [
        (item.role, tuple(type(part).__name__ for part in item.content))
        for item in semantic.input
        if isinstance(item, SemanticMessage)
    ] == [
        (MessageRole.USER, ("TextContent",)),
        (MessageRole.ASSISTANT, ("ReasoningSummary", "ToolCall", "ToolCall")),
        (MessageRole.TOOL, ("ToolResult",)),
        (MessageRole.TOOL, ("ToolResult",)),
    ]
    chat = await OpenAIChatRuntime().encode_request(semantic)
    assert [message.get("tool_call_id") for message in chat["messages"][2:]] == [
        "call_1",
        "call_2",
    ]


@pytest.mark.asyncio
async def test_user_text_signature_is_still_rejected() -> None:
    payload = _request(
        {"role": "user", "parts": [{"text": "hello", "thoughtSignature": "native-signature"}]}
    )

    with pytest.raises(ProtocolDecodeError) as raised:
        await _runtime().decode_request(payload)

    assert raised.value.path == "contents[0].parts[0].thoughtSignature"


@pytest.mark.asyncio
async def test_lone_empty_model_text_part_is_preserved() -> None:
    payload = _request(
        {"role": "user", "parts": [{"text": "hello"}]},
        {"role": "model", "parts": [{"text": ""}]},
        {"role": "user", "parts": [{"text": "again"}]},
    )

    semantic = await _runtime().decode_request(payload)

    # Only redundant empty text is removed; an otherwise empty turn keeps its shape.
    assert semantic.input[1] == SemanticMessage(
        role=MessageRole.ASSISTANT, content=(TextContent(""),)
    )


@pytest.mark.asyncio
async def test_response_repeats_foreign_reasoning_signature_on_first_function_call() -> None:
    state = _foreign_state()
    response = SemanticResponse(
        model=_MODEL,
        output=(
            SemanticMessage(
                role=MessageRole.ASSISTANT,
                content=(
                    ReasoningSummary("plan", opaque_state=state),
                    TextContent("Let me check."),
                    ToolCall("call_1", "lookup", {"q": 1}),
                    ToolCall("call_2", "lookup", {"q": 2}),
                ),
            ),
        ),
        terminal=TerminalMetadata(finish_reason="tool_calls", response_status="completed"),
    )
    states: dict[str, OpaqueState] = {}

    encoded = await _runtime(encode_opaque_state=_sealing_hook(states)).encode_response(response)

    signature = _base64_signature("rmr1.test.rs_1")
    # gemini-cli drops thought parts, so the first call repeats the same carrier.
    assert encoded["candidates"][0]["content"]["parts"] == [
        {"text": "plan", "thought": True, "thoughtSignature": signature},
        {"text": "Let me check."},
        {
            "functionCall": {"id": "call_1", "name": "lookup", "args": {"q": 1}},
            "thoughtSignature": signature,
        },
        {"functionCall": {"id": "call_2", "name": "lookup", "args": {"q": 2}}},
    ]
    assert states == {"rmr1.test.rs_1": state}


def test_stream_repeats_foreign_reasoning_signature_on_first_function_call() -> None:
    state = _foreign_state()
    states: dict[str, OpaqueState] = {}
    encoder = _runtime(encode_opaque_state=_sealing_hook(states)).new_stream_encoder()
    events = [
        SemanticEvent(type=SemanticEventType.RESPONSE_STARTED, metadata={"model": _MODEL}),
        SemanticEvent(type=SemanticEventType.REASONING_DELTA, delta="plan"),
        SemanticEvent(
            type=SemanticEventType.OUTPUT_ITEM,
            item_id="rs_1",
            item=ReasoningSummary("", opaque_state=state),
        ),
        SemanticEvent(type=SemanticEventType.TEXT_DELTA, delta="Let me check."),
        *(
            SemanticEvent(
                type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                item_id=f"call_{index}",
                delta=json.dumps({"q": index}),
                metadata={"tool_index": index, "call_id": f"call_{index}", "name": "lookup"},
            )
            for index in (1, 2)
        ),
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(finish_reason="tool_calls", response_status="completed"),
        ),
    ]

    parts = [
        part
        for event in events
        for frame in encoder.encode(event)
        for part in frame["candidates"][0]["content"]["parts"]
    ]

    signature = _base64_signature("rmr1.test.rs_1")
    assert parts == [
        {"text": "plan", "thought": True},
        {"text": "", "thought": True, "thoughtSignature": signature},
        {"text": "Let me check."},
        {
            "functionCall": {"id": "call_1", "name": "lookup", "args": {"q": 1}},
            "thoughtSignature": signature,
        },
        {"functionCall": {"id": "call_2", "name": "lookup", "args": {"q": 2}}},
    ]
    assert list(states) == ["rmr1.test.rs_1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "signature",
    [
        "native-signature",
        base64.b64encode(b"\x00\xffnative-state").decode("ascii"),
        _base64_signature("native-signature"),
        _base64_signature("rmr2x.native"),
    ],
)
async def test_native_thought_signatures_are_not_reencoded_or_unwrapped(signature: str) -> None:
    payload = _request(
        {
            "role": "model",
            "parts": [
                {"text": "trace", "thought": True, "thoughtSignature": signature},
                {
                    "functionCall": {"id": "call_1", "name": "lookup", "args": {}},
                    "thoughtSignature": signature,
                },
            ],
        }
    )
    runtime = _runtime()

    assert runtime.inspect_request(payload).reasoning_capsules == ()
    semantic = await runtime.decode_request(payload)
    encoded = await runtime.encode_request(semantic)

    assert encoded["contents"] == payload["contents"]


@pytest.mark.asyncio
async def test_response_round_trip_preserves_reasoning_usage_and_terminal() -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": "trace",
                            "thought": True,
                            "thoughtSignature": "native-signature",
                        },
                        {"text": "done"},
                    ],
                },
                "finishReason": "MAX_TOKENS",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 4,
            "totalTokenCount": 14,
            "cachedContentTokenCount": 3,
            "thoughtsTokenCount": 2,
        },
        "modelVersion": _MODEL,
    }
    runtime = _runtime()

    semantic = await runtime.decode_response(payload)

    output = semantic.output[0]
    assert isinstance(output, SemanticMessage)
    reasoning = output.content[0]
    assert isinstance(reasoning, ReasoningSummary)
    assert reasoning.opaque_state is not None
    assert reasoning.opaque_state.blob == "native-signature"
    assert semantic.usage == Usage(
        input_tokens=10,
        output_tokens=4,
        total_tokens=14,
        cached_input_tokens=3,
        reasoning_tokens=2,
    )
    assert semantic.terminal == TerminalMetadata(
        finish_reason="length",
        response_status="incomplete",
    )
    assert await runtime.encode_response(semantic) == payload


@pytest.mark.asyncio
async def test_safety_only_response_is_a_business_terminal() -> None:
    payload = {
        "promptFeedback": {
            "blockReason": "SAFETY",
            "blockReasonMessage": "blocked by policy",
            "safetyRatings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT"}],
        },
        "usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3},
        "modelVersion": _MODEL,
    }

    semantic = await _runtime().decode_response(payload)

    assert semantic.output == ()
    assert semantic.terminal == TerminalMetadata(
        finish_reason="content_filter",
        response_status="incomplete",
        transport_termination="explicit_terminal",
        incomplete_details={"reason": "content_filter"},
    )
    prompt_feedback = semantic.metadata["gemini_prompt_feedback"]
    assert isinstance(prompt_feedback, Mapping)
    assert prompt_feedback["blockReason"] == "SAFETY"
    assert semantic.usage == Usage(input_tokens=3, total_tokens=3)


def test_stream_decoder_preserves_thought_signature_and_emits_one_terminal() -> None:
    decoder = _runtime().new_stream_decoder(sequence_start=10)

    first = decoder.decode(
        {
            "modelVersion": _MODEL,
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "text": "trace",
                                "thought": True,
                                "thoughtSignature": "native-signature",
                            }
                        ],
                    },
                    "index": 0,
                }
            ],
        }
    )
    final = decoder.decode(
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "done"}]},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 2,
                "candidatesTokenCount": 3,
                "totalTokenCount": 5,
            },
        }
    )
    events = first + final

    assert [event.sequence for event in events] == list(range(10, 16))
    assert [event.type for event in events] == [
        SemanticEventType.RESPONSE_STARTED,
        SemanticEventType.REASONING_DELTA,
        SemanticEventType.OUTPUT_ITEM,
        SemanticEventType.TEXT_DELTA,
        SemanticEventType.USAGE,
        SemanticEventType.TERMINAL,
    ]
    opaque_item = events[2].item
    assert isinstance(opaque_item, ReasoningSummary)
    assert opaque_item.text == ""
    assert opaque_item.opaque_state is not None
    assert opaque_item.opaque_state.blob == "native-signature"
    assert decoder.finish_eof() == ()
    with pytest.raises(ProtocolDecodeError, match="after terminal"):
        decoder.decode({"candidates": []})


def test_safety_only_stream_frame_emits_one_business_terminal() -> None:
    decoder = _runtime().new_stream_decoder()

    events = decoder.decode(
        {
            "modelVersion": _MODEL,
            "promptFeedback": {
                "blockReason": "SAFETY",
                "blockReasonMessage": "blocked by policy",
            },
        }
    )

    assert [event.type for event in events] == [
        SemanticEventType.RESPONSE_STARTED,
        SemanticEventType.TERMINAL,
    ]
    assert events[-1].terminal == TerminalMetadata(
        finish_reason="content_filter",
        response_status="incomplete",
        transport_termination="explicit_terminal",
        incomplete_details={"reason": "content_filter"},
    )
    prompt_feedback = events[-1].metadata["gemini_prompt_feedback"]
    assert isinstance(prompt_feedback, Mapping)
    assert prompt_feedback["blockReason"] == "SAFETY"
    assert decoder.finish_eof() == ()


def test_stream_error_and_unexpected_eof_have_exactly_one_terminal() -> None:
    error_decoder = _runtime().new_stream_decoder()
    error_events = error_decoder.decode(
        {"error": {"code": 503, "status": "UNAVAILABLE", "message": "retry"}}
    )
    assert [event.type for event in error_events] == [
        SemanticEventType.ERROR,
        SemanticEventType.TERMINAL,
    ]
    assert error_decoder.finish_eof() == ()

    eof_events = _runtime().new_stream_decoder().finish_eof()
    assert [event.type for event in eof_events] == [
        SemanticEventType.ERROR,
        SemanticEventType.TERMINAL,
    ]
    assert eof_events[-1].terminal is not None
    assert eof_events[-1].terminal.error_code == "unexpected_eof"


def test_stream_encoder_uses_capsule_hook_and_rejects_post_terminal_event() -> None:
    state = OpaqueState(
        origin_protocol=WireProtocol.OPENAI_RESPONSES,
        origin_provider="github-copilot",
        origin_model=_MODEL,
        item_id="rs_1",
        blob="encrypted",
        origin_binding="copilot-responses",
    )
    calls = []

    def encode_capsule(
        state: OpaqueState,
        *,
        protocol: WireProtocol,
        model: str,
        item_id: str,
    ) -> str:
        calls.append((state, protocol, model, item_id))
        return "rmr1.key.payload"

    encoder = _runtime(encode_opaque_state=encode_capsule).new_stream_encoder()
    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.RESPONSE_STARTED,
                metadata={"model": _MODEL},
            )
        )
        == ()
    )
    reasoning_frame = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.OUTPUT_ITEM,
            output_index=0,
            item=ReasoningSummary("trace", opaque_state=state),
        )
    )[0]
    terminal_frame = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(finish_reason="stop", response_status="completed"),
        )
    )[0]

    assert reasoning_frame["candidates"][0]["content"]["parts"][0] == {
        "text": "trace",
        "thought": True,
        "thoughtSignature": _base64_signature("rmr1.key.payload"),
    }
    assert terminal_frame["candidates"][0]["finishReason"] == "STOP"
    assert calls == [(state, WireProtocol.GEMINI, _MODEL, "rs_1")]
    with pytest.raises(ProtocolRepresentabilityError, match="after terminal"):
        encoder.encode(SemanticEvent(type=SemanticEventType.TEXT_DELTA, delta="late"))


@pytest.mark.parametrize("foreign", [False, True])
def test_stream_encoder_preserves_function_call_thought_signature(foreign: bool) -> None:
    state = OpaqueState(
        origin_protocol=WireProtocol.OPENAI_CHAT if foreign else WireProtocol.GEMINI,
        origin_provider="github-copilot",
        origin_model=_MODEL,
        item_id="call_1",
        blob="native-signature",
        origin_binding="copilot-chat" if foreign else None,
    )
    encoder = _runtime(
        encode_opaque_state=lambda *_args, **_kwargs: "rmr1.key.payload"
    ).new_stream_encoder()
    encoder.encode(
        SemanticEvent(type=SemanticEventType.RESPONSE_STARTED, metadata={"model": _MODEL})
    )

    frame = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.OUTPUT_ITEM,
            output_index=0,
            item=ToolCall("call_1", "lookup", {"q": 1}, opaque_state=state),
            metadata={"output_item_done": True},
        )
    )[0]

    assert frame["candidates"][0]["content"]["parts"][0] == {
        "functionCall": {"id": "call_1", "name": "lookup", "args": {"q": 1}},
        "thoughtSignature": (
            _base64_signature("rmr1.key.payload") if foreign else "native-signature"
        ),
    }


_RESPONSES_REASONING_ITEM = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [{"type": "summary_text", "text": "private summary"}],
    "encrypted_content": "opaque-responses-state",
}


def _responses_reasoning_then_text_frames() -> list[dict]:
    """Raw Responses frames: reasoning at output_index 0, answer text at 1."""
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": _MODEL,
        "status": "in_progress",
        "output": [],
        "usage": None,
        "error": None,
        "incomplete_details": None,
    }
    message = {
        "type": "message",
        "id": "msg_1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "hello", "annotations": []}],
    }
    return [
        {"type": "response.created", "response": response},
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
        {"type": "response.output_item.done", "output_index": 0, "item": _RESPONSES_REASONING_ITEM},
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {**message, "status": "in_progress", "content": []},
        },
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 1,
            "content_index": 0,
            "delta": "hello",
        },
        {"type": "response.output_item.done", "output_index": 1, "item": message},
        {
            "type": "response.completed",
            "response": {
                **response,
                "status": "completed",
                "output": [_RESPONSES_REASONING_ITEM, message],
                "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
            },
        },
    ]


def _sealing_hook(states: dict[str, OpaqueState]) -> OpaqueStateEncodeHook:
    def encode_capsule(
        state: OpaqueState,
        *,
        protocol: WireProtocol,
        model: str,
        item_id: str,
    ) -> str:
        del protocol, model
        capsule = f"rmr1.test.{item_id}"
        states[capsule] = state
        return capsule

    return encode_capsule


def test_stream_encoder_accepts_responses_output_indices_after_reasoning() -> None:
    decoder = OpenAIResponsesRuntime(
        provider_name="github-copilot",
        binding_id="copilot-openai-responses",
    ).new_stream_decoder()
    states: dict[str, OpaqueState] = {}
    encoder = _runtime(encode_opaque_state=_sealing_hook(states)).new_stream_encoder()

    frames = [
        frame
        for upstream in _responses_reasoning_then_text_frames()
        for event in decoder.decode(upstream)
        for frame in encoder.encode(event)
    ]

    assert not [frame for frame in frames if "error" in frame], frames
    parts = [
        part
        for frame in frames
        for candidate in frame.get("candidates", [])
        for part in candidate.get("content", {}).get("parts", [])
    ]
    assert {"text": "private summary", "thought": True} in parts
    assert {"text": "hello"} in parts
    signatures = [part["thoughtSignature"] for part in parts if "thoughtSignature" in part]
    assert [base64.b64decode(signature).decode("ascii") for signature in signatures] == [
        "rmr1.test.rs_1"
    ]
    assert frames[-1]["candidates"][0]["finishReason"] == "STOP"


def test_stream_encoder_ignores_empty_output_lifecycle_events() -> None:
    encoder = _runtime().new_stream_encoder()

    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.RESPONSE_STARTED,
                metadata={"model": _MODEL},
            )
        )
        == ()
    )
    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.OUTPUT_ITEM,
                output_index=0,
                metadata={"output_item_type": "text"},
            )
        )
        == ()
    )
    text_frame = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TEXT_DELTA,
            output_index=0,
            delta="hello",
        )
    )
    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.OUTPUT_ITEM,
                output_index=0,
                metadata={"output_item_type": "text", "output_item_done": True},
            )
        )
        == ()
    )
    terminal_frame = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(finish_reason="stop", response_status="completed"),
        )
    )

    assert text_frame == (
        {
            "modelVersion": _MODEL,
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "hello"}]},
                    "index": 0,
                }
            ],
        },
    )
    assert terminal_frame[0]["candidates"][0]["finishReason"] == "STOP"
    with pytest.raises(ProtocolRepresentabilityError, match="after terminal"):
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.OUTPUT_ITEM,
                output_index=0,
                metadata={"output_item_done": True},
            )
        )


def test_stream_encoder_buffers_tool_deltas_until_gemini_can_emit_json_object() -> None:
    encoder = _runtime().new_stream_encoder()
    encoder.encode(
        SemanticEvent(
            type=SemanticEventType.RESPONSE_STARTED,
            metadata={"model": _MODEL},
        )
    )

    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                output_index=2,
                item_id="call_1",
                delta="",
                metadata={"call_id": "call_1", "name": "lookup"},
            )
        )
        == ()
    )
    for delta in ('{"city"', ':"Shanghai"}'):
        assert (
            encoder.encode(
                SemanticEvent(
                    type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                    output_index=2,
                    delta=delta,
                )
            )
            == ()
        )

    # Usage is held for the terminal chunk instead of producing a candidate-less chunk.
    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.USAGE,
                usage=Usage(input_tokens=3, output_tokens=4, total_tokens=7),
            )
        )
        == ()
    )
    frames = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(
                finish_reason="tool_calls",
                response_status="completed",
            ),
        )
    )

    assert frames == (
        {
            "modelVersion": _MODEL,
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "id": "call_1",
                                    "name": "lookup",
                                    "args": {"city": "Shanghai"},
                                }
                            }
                        ],
                    },
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 3,
                "candidatesTokenCount": 4,
                "totalTokenCount": 7,
            },
        },
    )


def test_stream_encoder_terminal_chunk_is_a_valid_chat_history_candidate() -> None:
    encoder = _runtime().new_stream_encoder()
    encoder.encode(
        SemanticEvent(type=SemanticEventType.RESPONSE_STARTED, metadata={"model": _MODEL})
    )
    text_frames = encoder.encode(SemanticEvent(type=SemanticEventType.TEXT_DELTA, delta="hi"))
    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.USAGE,
                usage=Usage(input_tokens=1, output_tokens=2, total_tokens=3),
            )
        )
        == ()
    )
    terminal_frames = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(finish_reason="stop", response_status="completed"),
        )
    )

    # google-genai chats keep a streamed turn only if every chunk has a
    # candidate whose content has at least one non-empty part object.
    for frame in (*text_frames, *terminal_frames):
        parts = frame["candidates"][0]["content"]["parts"]
        assert parts and all(parts)
    assert terminal_frames == (
        {
            "modelVersion": _MODEL,
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": ""}]},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1,
                "candidatesTokenCount": 2,
                "totalTokenCount": 3,
            },
        },
    )


@pytest.mark.parametrize("index_source", ["output_index", "tool_index", "both"])
def test_stream_encoder_keeps_interleaved_parallel_calls_separate(index_source: str) -> None:
    encoder = _runtime().new_stream_encoder()
    encoder.encode(
        SemanticEvent(type=SemanticEventType.RESPONSE_STARTED, metadata={"model": _MODEL})
    )
    for index, delta in [(1, '{"q":'), (3, '{"q":'), (3, "3}"), (1, "1}")]:
        metadata: dict[str, FrozenJsonValue] = {"call_id": f"call_{index}", "name": "lookup"}
        if index_source == "tool_index":
            metadata["tool_index"] = index
        elif index_source == "both":
            metadata["tool_index"] = 4 - index
        assert (
            encoder.encode(
                SemanticEvent(
                    type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                    output_index=index if index_source != "tool_index" else None,
                    delta=delta,
                    metadata=metadata,
                )
            )
            == ()
        )

    (call_frame,) = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(finish_reason="tool_calls", response_status="completed"),
        )
    )

    assert call_frame["candidates"][0]["content"]["parts"] == [
        {"functionCall": {"id": f"call_{index}", "name": "lookup", "args": {"q": index}}}
        for index in (1, 3)
    ]
    assert call_frame["candidates"][0]["finishReason"] == "STOP"


def test_stream_encoder_treats_missing_legacy_tool_index_as_first_call() -> None:
    encoder = _runtime().new_stream_encoder()
    encoder.encode(
        SemanticEvent(type=SemanticEventType.RESPONSE_STARTED, metadata={"model": _MODEL})
    )

    # Legacy Chat chunks always carry the key, even when the upstream omitted ``index``.
    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.OUTPUT_ITEM,
                item_id="call_1",
                item=ToolCall(call_id="call_1", name="lookup"),
                metadata={"tool_index": None},
            )
        )
        == ()
    )
    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                item_id="call_1",
                delta='{"q":1}',
                metadata={"tool_index": None, "name": "lookup"},
            )
        )
        == ()
    )
    call_frame = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(finish_reason="tool_calls", response_status="completed"),
        )
    )[0]

    assert call_frame["candidates"][0]["content"]["parts"] == [
        {"functionCall": {"id": "call_1", "name": "lookup", "args": {"q": 1}}}
    ]


@pytest.mark.parametrize("source", ["chat", "legacy"])
@pytest.mark.parametrize("tool_index", [0, None])
def test_stream_encoder_starts_new_buffer_when_chat_index_is_reused(
    source: str, tool_index: int | None
) -> None:
    encoder = _runtime().new_stream_encoder()
    encoder.encode(
        SemanticEvent(type=SemanticEventType.RESPONSE_STARTED, metadata={"model": _MODEL})
    )
    for index in range(2):
        call_id = f"call_{index}"
        if source == "legacy":
            # Legacy chunks announce the call, then carry its ID only on item_id.
            encoder.encode(
                SemanticEvent(
                    type=SemanticEventType.OUTPUT_ITEM,
                    item_id=call_id,
                    item=ToolCall(call_id=call_id, name="lookup"),
                    metadata={"tool_index": tool_index},
                )
            )
            fragments = [
                ({"tool_index": tool_index, "name": "lookup"}, call_id, '{"q":'),
                ({"tool_index": tool_index, "name": None}, None, f"{index}}}"),
            ]
        else:
            # The raw Chat decoder repeats the per-index state on every fragment.
            metadata = {"tool_index": tool_index, "call_id": call_id, "name": "lookup"}
            fragments = [(metadata, call_id, '{"q":'), (metadata, call_id, f"{index}}}")]
        for metadata, item_id, delta in fragments:
            assert (
                encoder.encode(
                    SemanticEvent(
                        type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                        item_id=item_id,
                        delta=delta,
                        metadata=metadata,
                    )
                )
                == ()
            )

    call_frame = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(finish_reason="tool_calls", response_status="completed"),
        )
    )[0]

    assert call_frame["candidates"][0]["content"]["parts"] == [
        {"functionCall": {"id": f"call_{index}", "name": "lookup", "args": {"q": index}}}
        for index in range(2)
    ]


@pytest.mark.parametrize("event_type", ["item", "delta"])
def test_stream_encoder_rejects_call_id_change_within_output_item(event_type: str) -> None:
    encoder = _runtime().new_stream_encoder()
    encoder.encode(
        SemanticEvent(type=SemanticEventType.RESPONSE_STARTED, metadata={"model": _MODEL})
    )
    encoder.encode(
        SemanticEvent(
            type=SemanticEventType.OUTPUT_ITEM,
            output_index=1,
            item_id="call_1",
            item=ToolCall(call_id="call_1", name="lookup"),
        )
    )

    # Responses and Messages identify one item per output_index; a new ID there
    # is a provider protocol violation rather than a new parallel call.
    with pytest.raises(ProtocolRepresentabilityError, match="tool call ID changed"):
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.OUTPUT_ITEM,
                output_index=1,
                item_id="call_2",
                item=ToolCall(call_id="call_2", name="lookup"),
            )
            if event_type == "item"
            else SemanticEvent(
                type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                output_index=1,
                delta="{}",
                metadata={"call_id": "call_2", "name": "lookup"},
            )
        )


@pytest.mark.parametrize("tool_index", [-1, True, "1"])
def test_stream_encoder_rejects_invalid_chat_tool_indices(tool_index: FrozenJsonValue) -> None:
    encoder = _runtime().new_stream_encoder()

    with pytest.raises(ProtocolRepresentabilityError, match="tool output index"):
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                delta="{}",
                metadata={"tool_index": tool_index, "call_id": "call_1", "name": "lookup"},
            )
        )


def test_stream_encoder_flushes_anthropic_tool_lifecycle_without_duplication() -> None:
    encoder = _runtime().new_stream_encoder()

    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.OUTPUT_ITEM,
                output_index=1,
                item_id="call_1",
                item=ToolCall(call_id="call_1", name="lookup"),
                metadata={"model": _MODEL},
            )
        )
        == ()
    )
    assert (
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
                output_index=1,
                item_id="call_1",
                delta='{"q":1}',
                metadata={"name": "lookup"},
            )
        )
        == ()
    )
    frames = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.OUTPUT_ITEM,
            output_index=1,
            item_id="call_1",
            metadata={
                "output_item_type": "tool_use",
                "output_item_done": True,
            },
        )
    )

    assert len(frames) == 1
    assert frames[0]["candidates"][0]["content"]["parts"] == [
        {
            "functionCall": {
                "id": "call_1",
                "name": "lookup",
                "args": {"q": 1},
            }
        }
    ]
    terminal = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(finish_reason="stop", response_status="completed"),
        )
    )
    assert len(terminal) == 1


def test_stream_encoder_rejects_incomplete_tool_json_at_terminal() -> None:
    encoder = _runtime().new_stream_encoder()
    encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TOOL_ARGUMENTS_DELTA,
            output_index=0,
            delta='{"city":"Shanghai',
            metadata={"model": _MODEL, "call_id": "call_1", "name": "lookup"},
        )
    )

    with pytest.raises(ProtocolRepresentabilityError, match="must contain valid JSON"):
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.TERMINAL,
                terminal=TerminalMetadata(
                    finish_reason="length",
                    response_status="incomplete",
                ),
            )
        )


def test_stream_encoder_still_rejects_unsupported_nonempty_output_item() -> None:
    encoder = _runtime().new_stream_encoder()

    with pytest.raises(ProtocolRepresentabilityError, match="unsupported output ToolResult"):
        encoder.encode(
            SemanticEvent(
                type=SemanticEventType.OUTPUT_ITEM,
                output_index=0,
                item=ToolResult(call_id="call_1", structured_content={"answer": 1}),
                metadata={"model": _MODEL},
            )
        )


def test_stream_encoder_eof_is_one_error_frame() -> None:
    encoder = _runtime().new_stream_encoder()

    assert encoder.finish_eof() == (
        {
            "error": {
                "code": "unexpected_eof",
                "message": "Semantic event stream ended before terminal event",
            }
        },
    )
    assert encoder.finish_eof() == ()


def test_stream_encoder_projects_cross_protocol_unexpected_eof_as_gemini_internal() -> None:
    encoder = _runtime().new_stream_encoder()

    assert encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(
                error_code="unexpected_eof",
                error_message="Upstream stream ended before an explicit terminal event",
                response_status="failed",
                transport_termination="unexpected_eof",
            ),
        )
    ) == (
        {
            "error": {
                "code": 502,
                "message": "Upstream stream ended before an explicit terminal event",
                "status": "INTERNAL",
                "details": [{"reason": "unexpected_eof"}],
            }
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "cancelled", "unknown"])
async def test_nonstream_rejects_non_success_terminal_without_error(status: str) -> None:
    response = SemanticResponse(
        id="response_1",
        model=_MODEL,
        output=(
            SemanticMessage(
                role=MessageRole.ASSISTANT,
                content=(TextContent("partial"),),
            ),
        ),
        terminal=TerminalMetadata(response_status=status),
    )

    with pytest.raises(ProtocolRepresentabilityError) as raised:
        await _runtime().encode_response(response)

    assert raised.value.path == "response.terminal.response_status"


@pytest.mark.parametrize(
    ("status", "code", "gemini_status", "reason", "message"),
    [
        ("failed", 502, "INTERNAL", "upstream_error", "Upstream response failed"),
        (
            "cancelled",
            499,
            "CANCELLED",
            "upstream_cancelled",
            "Upstream response was cancelled",
        ),
        (
            "unknown",
            502,
            "INTERNAL",
            "upstream_status_unknown",
            "Upstream response ended with an unknown status",
        ),
    ],
)
def test_stream_projects_non_success_terminal_without_error(
    status: str,
    code: int,
    gemini_status: str,
    reason: str,
    message: str,
) -> None:
    encoder = _runtime().new_stream_encoder()

    frames = encoder.encode(
        SemanticEvent(
            type=SemanticEventType.TERMINAL,
            terminal=TerminalMetadata(response_status=status),
        )
    )

    assert frames == (
        {
            "error": {
                "code": code,
                "message": message,
                "status": gemini_status,
                "details": [{"reason": reason}],
            }
        },
    )
    assert encoder.finish_eof() == ()


@pytest.mark.asyncio
async def test_incomplete_terminal_keeps_max_tokens_projection() -> None:
    terminal = TerminalMetadata(finish_reason="length", response_status="incomplete")
    response = SemanticResponse(
        id="response_1",
        model=_MODEL,
        output=(
            SemanticMessage(
                role=MessageRole.ASSISTANT,
                content=(TextContent("partial"),),
            ),
        ),
        terminal=terminal,
    )

    encoded = await _runtime().encode_response(response)
    encoder = _runtime().new_stream_encoder()
    stream_frames = encoder.encode(
        SemanticEvent(type=SemanticEventType.TERMINAL, terminal=terminal)
    )

    assert encoded["candidates"][0]["finishReason"] == "MAX_TOKENS"
    assert len(stream_frames) == 1
    assert stream_frames[0]["candidates"][0]["finishReason"] == "MAX_TOKENS"
