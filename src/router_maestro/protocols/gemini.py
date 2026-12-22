"""Concrete Gemini generateContent protocol runtime.

Gemini carries its model and streaming mode in the endpoint rather than the
JSON body.  A dispatcher therefore supplies endpoint context through the
runtime constructor or ``decode_request_for_model``.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from router_maestro.protocols._wire import (
    decode_reject,
    is_reasoning_capsule_carrier,
    optional_bool,
    optional_int,
    optional_number,
    optional_string,
    reject,
    reject_unknown_keys,
    require_list,
    require_mapping,
    require_string,
    thaw_json,
)
from router_maestro.protocols.models import (
    FileContent,
    ImageContent,
    MessageRole,
    OpaqueState,
    ReasoningConfig,
    ReasoningSummary,
    RefusalContent,
    RequestManifest,
    SemanticEvent,
    SemanticEventType,
    SemanticMessage,
    SemanticRequest,
    SemanticResponse,
    TerminalMetadata,
    TextContent,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    ToolResult,
    Usage,
    UsageMode,
    WireProtocol,
)
from router_maestro.protocols.runtime import OpaqueStateDecodeHook, OpaqueStateEncodeHook
from router_maestro.utils.reasoning import VALID_EFFORTS

_PROTOCOL = WireProtocol.GEMINI
_REQUEST_FIELDS = frozenset(
    {"contents", "systemInstruction", "generationConfig", "tools", "toolConfig", "model"}
)
_CONTENT_FIELDS = frozenset({"role", "parts"})
_MEDIA_FIELDS = frozenset({"inlineData", "fileData", "mediaResolution"})
_MEDIA_LEVELS = frozenset(
    {
        "MEDIA_RESOLUTION_UNSPECIFIED",
        "MEDIA_RESOLUTION_LOW",
        "MEDIA_RESOLUTION_MEDIUM",
        "MEDIA_RESOLUTION_HIGH",
        "MEDIA_RESOLUTION_ULTRA_HIGH",
    }
)
_PART_FIELDS = frozenset(
    {
        "text",
        "functionCall",
        "functionResponse",
        *_MEDIA_FIELDS,
        "thought",
        "thoughtSignature",
    }
)
_GENERATION_FIELDS = frozenset(
    {
        "temperature",
        "topP",
        "topK",
        "maxOutputTokens",
        "stopSequences",
        "candidateCount",
        "responseMimeType",
        "responseSchema",
        "responseJsonSchema",
        "frequencyPenalty",
        "presencePenalty",
        "thinkingConfig",
    }
)
_FINISH_TO_SEMANTIC = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
}
_FINISH_FROM_SEMANTIC = {
    "stop": "STOP",
    "length": "MAX_TOKENS",
    "tool_calls": "STOP",
    "content_filter": "SAFETY",
    "STOP": "STOP",
    "MAX_TOKENS": "MAX_TOKENS",
    "SAFETY": "SAFETY",
    "RECITATION": "RECITATION",
}
_NON_SUCCESS_TERMINAL_ERRORS = {
    "failed": (502, "INTERNAL", "upstream_error", "Upstream response failed"),
    "cancelled": (499, "CANCELLED", "upstream_cancelled", "Upstream response was cancelled"),
    "unknown": (
        502,
        "INTERNAL",
        "upstream_status_unknown",
        "Upstream response ended with an unknown status",
    ),
}
_NON_SUCCESS_TRANSPORT_STATUSES = {
    "exception": "failed",
    "client_cancelled": "cancelled",
    "unexpected_eof": "unknown",
}
# Google-documented placeholders that only bypass Gemini's signature validator.
# gemini-cli adds the first one to every unsigned first functionCall of a model
# turn. They carry no provider state, so they are not an opaque continuation.
_GEMINI_PLACEHOLDER_SIGNATURES = frozenset(
    {"skip_thought_signature_validator", "context_engineering_is_the_way_to_go"}
)
# google-genai ThinkingLevel values; each is also a semantic effort tier.
_GEMINI_THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")


def _terminal_status_error(terminal: TerminalMetadata) -> tuple[int, str, str, str] | None:
    """Return a safe Gemini error when a terminal cannot mean successful completion."""
    status = terminal.response_status
    if status is None:
        status = _NON_SUCCESS_TRANSPORT_STATUSES.get(terminal.transport_termination or "")
    if status in _NON_SUCCESS_TERMINAL_ERRORS:
        return _NON_SUCCESS_TERMINAL_ERRORS[status]
    if status not in {None, "completed", "incomplete"}:
        reject(_PROTOCOL, "response.terminal.response_status", f"unsupported value {status!r}")
    return None


@dataclass(slots=True)
class _PendingToolCall:
    """Small per-call buffer required by Gemini's object-valued functionCall."""

    index: int
    call_id: str | None = None
    name: str | None = None
    kind: str = "function"
    seed_arguments: Mapping[str, Any] | None = None
    argument_parts: list[str] = field(default_factory=list)
    opaque_state: OpaqueState | None = None


class GeminiRuntime:
    """Strict Gemini wire codec for semantic conversion paths."""

    protocol = _PROTOCOL

    def __init__(
        self,
        default_model: str | None = None,
        *,
        stream: bool = False,
        origin_provider: str | None = None,
        decode_opaque_state: OpaqueStateDecodeHook | None = None,
        encode_opaque_state: OpaqueStateEncodeHook | None = None,
    ) -> None:
        self.default_model = default_model
        self.stream = stream
        self.origin_provider = origin_provider
        self.decode_opaque_state = decode_opaque_state
        self.encode_opaque_state = encode_opaque_state
        self._stream_decoder: ContextVar[GeminiStreamDecoder | None] = ContextVar(
            f"gemini_stream_decoder_{id(self)}",
            default=None,
        )
        self._stream_encoder: ContextVar[GeminiStreamEncoder | None] = ContextVar(
            f"gemini_stream_encoder_{id(self)}",
            default=None,
        )

    def inspect_request(self, payload: Mapping[str, Any]) -> RequestManifest:
        model = payload.get("model")
        if not isinstance(model, str):
            model = self.default_model
        contents = payload.get("contents")
        opaque_carriers = _thought_signatures(contents)
        generation = payload.get("generationConfig")
        generation = generation if isinstance(generation, Mapping) else {}
        return RequestManifest(
            protocol=self.protocol,
            model=model,
            stream=self.stream,
            tools=bool(payload.get("tools")),
            images=_has_gemini_media(contents, image=True),
            files=_has_gemini_media(contents, image=False),
            reasoning=_has_field(payload, "thinkingConfig")
            or _has_truthy_field(payload, "thought"),
            reasoning_capsules=tuple(
                carrier for carrier in opaque_carriers if is_reasoning_capsule_carrier(carrier)
            ),
            opaque_continuation=bool(opaque_carriers),
            structured_output=(
                generation.get("responseSchema") is not None
                or generation.get("responseJsonSchema") is not None
            ),
            max_output_tokens=(
                generation.get("maxOutputTokens")
                if isinstance(generation.get("maxOutputTokens"), int)
                else None
            ),
        )

    async def decode_request(self, payload: Mapping[str, Any]) -> SemanticRequest:
        model = payload.get("model")
        if not isinstance(model, str):
            model = self.default_model
        if not model:
            decode_reject(
                _PROTOCOL,
                "model",
                "Gemini model is endpoint context; configure default_model or use "
                "decode_request_for_model",
            )
        return _decode_request(
            payload,
            model=model,
            stream=self.stream,
            origin_provider=self.origin_provider,
            decode_opaque_state=self.decode_opaque_state,
        )

    async def decode_request_for_model(
        self,
        payload: Mapping[str, Any],
        *,
        model: str,
        stream: bool | None = None,
    ) -> SemanticRequest:
        if not model:
            decode_reject(_PROTOCOL, "model", "endpoint model cannot be empty")
        return _decode_request(
            payload,
            model=model,
            stream=self.stream if stream is None else stream,
            origin_provider=self.origin_provider,
            decode_opaque_state=self.decode_opaque_state,
        )

    async def encode_request(self, request: SemanticRequest) -> Mapping[str, Any]:
        return _encode_request(request, encode_opaque_state=self.encode_opaque_state)

    async def decode_response(self, payload: Mapping[str, Any]) -> SemanticResponse:
        return _decode_response(
            payload,
            fallback_model=self.default_model,
            origin_provider=self.origin_provider,
            decode_opaque_state=self.decode_opaque_state,
        )

    async def encode_response(self, response: SemanticResponse) -> Mapping[str, Any]:
        return _encode_response(response, encode_opaque_state=self.encode_opaque_state)

    def new_stream_decoder(self, *, sequence_start: int = 0) -> GeminiStreamDecoder:
        """Create isolated state for one upstream Gemini response stream."""
        return GeminiStreamDecoder(
            default_model=self.default_model,
            origin_provider=self.origin_provider,
            decode_opaque_state=self.decode_opaque_state,
            sequence_start=sequence_start,
        )

    def new_stream_encoder(self, *, model: str | None = None) -> GeminiStreamEncoder:
        """Create isolated state for one downstream Gemini response stream."""
        return GeminiStreamEncoder(
            model=model or self.default_model,
            encode_opaque_state=self.encode_opaque_state,
        )

    async def decode_stream_event(
        self,
        payload: Mapping[str, Any],
    ) -> tuple[SemanticEvent, ...]:
        """Convenience delegate for one stream per async context."""
        decoder = self._stream_decoder.get()
        if decoder is None or (decoder.terminal and "candidates" in payload):
            decoder = self.new_stream_decoder()
            self._stream_decoder.set(decoder)
        return decoder.decode(payload)

    async def encode_stream_event(
        self,
        event: SemanticEvent,
    ) -> tuple[Mapping[str, Any], ...]:
        """Convenience delegate for one stream per async context."""
        encoder = self._stream_encoder.get()
        if encoder is None or (
            encoder.terminal and event.type is SemanticEventType.RESPONSE_STARTED
        ):
            metadata_model = event.metadata.get("model")
            encoder = self.new_stream_encoder(
                model=metadata_model if isinstance(metadata_model, str) else None
            )
            self._stream_encoder.set(encoder)
        return encoder.encode(event)


def _has_truthy_field(value: object, field: str) -> bool:
    if isinstance(value, Mapping):
        return value.get(field) is True or any(
            _has_truthy_field(item, field) for item in value.values()
        )
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return any(_has_truthy_field(item, field) for item in value)
    return False


def _has_field(value: object, field: str) -> bool:
    if isinstance(value, Mapping):
        return (field in value and value.get(field) is not None) or any(
            _has_field(item, field) for item in value.values()
        )
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return any(_has_field(item, field) for item in value)
    return False


def _unwrap_reasoning_capsule(signature: str) -> str:
    """Unwrap Base64 carriers for RM capsules and documented placeholders."""
    if is_reasoning_capsule_carrier(signature) or signature in _GEMINI_PLACEHOLDER_SIGNATURES:
        return signature
    # proto3 JSON bytes may be re-serialized without padding or with MIME line
    # breaks; capsule and placeholder bytes are ASCII, so URL-safe and standard forms match.
    compact = "".join(signature.split())
    try:
        decoded = base64.b64decode(compact + "=" * (-len(compact) % 4), validate=True).decode(
            "utf-8"
        )
    except ValueError:
        return signature
    if is_reasoning_capsule_carrier(decoded) or decoded in _GEMINI_PLACEHOLDER_SIGNATURES:
        return decoded
    return signature


def _thought_signatures(contents: object) -> tuple[str, ...]:
    """Collect part-level signatures and recognize RM carriers without decrypting them.

    Only ``contents[*].parts[*].thoughtSignature`` is a Gemini carrier. Tool
    arguments and results are opaque user data, even when they contain JSON
    copied from another Gemini response.
    """
    if not isinstance(contents, list | tuple):
        return ()
    signatures: list[str] = []
    for content in contents:
        parts = content.get("parts") if isinstance(content, Mapping) else None
        if not isinstance(parts, list | tuple):
            continue
        for part in parts:
            signature = part.get("thoughtSignature") if isinstance(part, Mapping) else None
            if isinstance(signature, str):
                unwrapped = _unwrap_reasoning_capsule(signature)
                if unwrapped not in _GEMINI_PLACEHOLDER_SIGNATURES:
                    signatures.append(unwrapped)
    return tuple(signatures)


def _has_gemini_media(value: object, *, image: bool) -> bool:
    """Classify Gemini inline/file data by MIME type during cheap inspection."""
    if isinstance(value, Mapping):
        for field in ("inlineData", "fileData"):
            media = value.get(field)
            if not isinstance(media, Mapping):
                continue
            media_type = media.get("mimeType")
            is_image = isinstance(media_type, str) and media_type.startswith("image/")
            if is_image is image:
                return True
        return any(_has_gemini_media(nested, image=image) for nested in value.values())
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return any(_has_gemini_media(nested, image=image) for nested in value)
    return False


class GeminiStreamDecoder:
    """Stateful decoder for exactly one Gemini streaming response."""

    def __init__(
        self,
        *,
        default_model: str | None = None,
        origin_provider: str | None = None,
        decode_opaque_state: OpaqueStateDecodeHook | None = None,
        sequence_start: int = 0,
    ) -> None:
        self.model = default_model
        self.origin_provider = origin_provider
        self.decode_opaque_state = decode_opaque_state
        self._sequence = sequence_start
        self._started = False
        self._terminal = False

    @property
    def terminal(self) -> bool:
        return self._terminal

    def decode(self, payload: Mapping[str, Any]) -> tuple[SemanticEvent, ...]:
        frame = require_mapping(payload, protocol=_PROTOCOL, parameter="stream")
        if self._terminal:
            decode_reject(_PROTOCOL, "stream", "frame arrived after terminal event")
        if "error" in frame:
            return self._decode_error(frame)
        reject_unknown_keys(
            frame,
            frozenset({"candidates", "usageMetadata", "modelVersion", "promptFeedback"}),
            protocol=_PROTOCOL,
            parameter="stream",
        )
        model_value = frame.get("modelVersion")
        if model_value is not None:
            model = require_string(
                model_value,
                protocol=_PROTOCOL,
                parameter="stream.modelVersion",
                allow_empty=False,
            )
            if self.model is not None and self.model != model:
                decode_reject(_PROTOCOL, "stream.modelVersion", "model changed within stream")
            self.model = model

        specs: list[tuple[SemanticEventType, dict[str, Any]]] = []
        if not self._started:
            self._started = True
            metadata = {"model": self.model} if self.model is not None else {}
            specs.append((SemanticEventType.RESPONSE_STARTED, {"metadata": metadata}))

        prompt_feedback, terminal = _decode_prompt_feedback(
            frame.get("promptFeedback"),
            parameter="stream.promptFeedback",
        )
        if frame.get("candidates") is not None:
            candidates = require_list(
                frame.get("candidates"), protocol=_PROTOCOL, parameter="stream.candidates"
            )
            if not candidates and terminal is not None:
                candidates = ()
            if len(candidates) != 1:
                if candidates or terminal is None:
                    decode_reject(
                        _PROTOCOL,
                        "stream.candidates",
                        "exactly one candidate is required",
                    )
            else:
                if terminal is not None:
                    decode_reject(
                        _PROTOCOL,
                        "stream.promptFeedback",
                        "blocked prompt cannot include an output candidate",
                    )
                candidate = require_mapping(
                    candidates[0], protocol=_PROTOCOL, parameter="stream.candidates[0]"
                )
                reject_unknown_keys(
                    candidate,
                    frozenset({"content", "finishReason", "index"}),
                    protocol=_PROTOCOL,
                    parameter="stream.candidates[0]",
                )
                index = optional_int(
                    candidate.get("index", 0),
                    protocol=_PROTOCOL,
                    parameter="stream.candidates[0].index",
                )
                if index != 0:
                    decode_reject(_PROTOCOL, "stream.candidates[0].index", "must be zero")
                if candidate.get("content") is not None:
                    if not self.model:
                        decode_reject(
                            _PROTOCOL,
                            "stream.modelVersion",
                            "reasoning-safe stream decoding requires model context",
                        )
                    messages = _decode_content(
                        candidate["content"],
                        parameter="stream.candidates[0].content",
                        content_index=0,
                        model=self.model,
                        prior_calls={},
                        origin_provider=self.origin_provider,
                        decode_opaque_state=self.decode_opaque_state,
                    )
                    if len(messages) != 1 or messages[0].role is not MessageRole.ASSISTANT:
                        decode_reject(
                            _PROTOCOL,
                            "stream.candidates[0].content",
                            "candidate content must be one model message",
                        )
                    for part in messages[0].content:
                        specs.extend(self._part_events(part, output_index=0))
                finish = optional_string(
                    candidate.get("finishReason"),
                    protocol=_PROTOCOL,
                    parameter="stream.candidates[0].finishReason",
                )
                if finish is not None:
                    semantic_finish = _FINISH_TO_SEMANTIC.get(finish)
                    if semantic_finish is None:
                        decode_reject(
                            _PROTOCOL,
                            "stream.candidates[0].finishReason",
                            f"unsupported finish reason {finish!r}",
                        )
                    terminal = TerminalMetadata(
                        finish_reason=semantic_finish,
                        response_status=(
                            "incomplete"
                            if semantic_finish in {"length", "content_filter"}
                            else "completed"
                        ),
                    )
        if frame.get("usageMetadata") is not None:
            usage = _decode_usage(frame["usageMetadata"])
            if usage is not None:
                specs.append((SemanticEventType.USAGE, {"usage": usage}))
        if terminal is not None:
            metadata = (
                {"gemini_prompt_feedback": prompt_feedback} if prompt_feedback is not None else {}
            )
            specs.append((SemanticEventType.TERMINAL, {"terminal": terminal, "metadata": metadata}))
            self._terminal = True
        return self._events(*specs)

    def finish_eof(self) -> tuple[SemanticEvent, ...]:
        """Convert EOF without finishReason into one safe terminal pair."""
        if self._terminal:
            return ()
        terminal = TerminalMetadata(
            error_code="unexpected_eof",
            error_message="Upstream stream ended before finishReason",
            response_status="unknown",
        )
        self._terminal = True
        return self._events(
            (SemanticEventType.ERROR, {"terminal": terminal}),
            (SemanticEventType.TERMINAL, {"terminal": terminal}),
            common_metadata={"transport_termination": "unexpected_eof"},
        )

    def _part_events(
        self,
        part: object,
        *,
        output_index: int,
    ) -> list[tuple[SemanticEventType, dict[str, Any]]]:
        if isinstance(part, TextContent):
            return [
                (SemanticEventType.TEXT_DELTA, {"output_index": output_index, "delta": part.text})
            ]
        if isinstance(part, ReasoningSummary):
            events: list[tuple[SemanticEventType, dict[str, Any]]] = []
            if part.text:
                events.append(
                    (
                        SemanticEventType.REASONING_DELTA,
                        {"output_index": output_index, "delta": part.text},
                    )
                )
            if part.opaque_state is not None:
                events.append(
                    (
                        SemanticEventType.OUTPUT_ITEM,
                        {
                            "output_index": output_index,
                            "item_id": part.opaque_state.item_id,
                            # The text was already emitted as a reasoning delta.
                            # This item carries only the opaque continuation so a
                            # target encoder cannot duplicate visible reasoning.
                            "item": ReasoningSummary("", opaque_state=part.opaque_state),
                            "metadata": {"output_item_type": "reasoning"},
                        },
                    )
                )
            return events
        if isinstance(part, ToolCall):
            return [
                (
                    SemanticEventType.OUTPUT_ITEM,
                    {
                        "output_index": output_index,
                        "item_id": part.call_id,
                        "item": part,
                        "metadata": {"output_item_type": "function_call"},
                    },
                )
            ]
        if isinstance(part, ImageContent | FileContent):
            return [
                (
                    SemanticEventType.OUTPUT_ITEM,
                    {"output_index": output_index, "item": part},
                )
            ]
        decode_reject(_PROTOCOL, "stream.candidates[0].content", "unsupported output part")

    def _decode_error(self, frame: Mapping[str, Any]) -> tuple[SemanticEvent, ...]:
        reject_unknown_keys(
            frame,
            frozenset({"error"}),
            protocol=_PROTOCOL,
            parameter="stream",
        )
        error = require_mapping(frame.get("error"), protocol=_PROTOCOL, parameter="stream.error")
        code_value = error.get("status", error.get("code", "upstream_error"))
        code = str(code_value)
        message = require_string(
            error.get("message"),
            protocol=_PROTOCOL,
            parameter="stream.error.message",
        )
        terminal = TerminalMetadata(
            error_code=code,
            error_message=message,
            response_status="failed",
        )
        self._terminal = True
        return self._events(
            (SemanticEventType.ERROR, {"terminal": terminal}),
            (SemanticEventType.TERMINAL, {"terminal": terminal}),
            common_metadata={"transport_termination": "exception"},
        )

    def _events(
        self,
        *specs: tuple[SemanticEventType, dict[str, Any]],
        common_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[SemanticEvent, ...]:
        events = []
        for event_type, values in specs:
            metadata = dict(common_metadata or {})
            metadata.update(values.pop("metadata", {}))
            events.append(
                SemanticEvent(
                    type=event_type,
                    sequence=self._sequence,
                    metadata=metadata,
                    **values,
                )
            )
            self._sequence += 1
        return tuple(events)


class GeminiStreamEncoder:
    """Stateful encoder for exactly one Gemini streaming response."""

    def __init__(
        self,
        *,
        model: str | None = None,
        encode_opaque_state: OpaqueStateEncodeHook | None = None,
    ) -> None:
        self.model = model
        self.encode_opaque_state = encode_opaque_state
        self._terminal = False
        self._pending_error: TerminalMetadata | None = None
        # google-genai chat helpers discard a whole streamed turn when any chunk
        # lacks a candidate with parts, so usage rides on the terminal candidate.
        self._pending_usage: dict[str, Any] | None = None
        # Sealed reasoning carrier repeated on the next unsigned functionCall.
        self._carried_signature: str | None = None
        # Buffers in arrival order, plus the buffer currently receiving each index.
        self._pending_tool_calls: list[_PendingToolCall] = []
        self._active_tool_calls: dict[int, _PendingToolCall] = {}
        self._flushed_tool_calls: set[int] = set()

    @property
    def terminal(self) -> bool:
        return self._terminal

    def encode(self, event: SemanticEvent) -> tuple[Mapping[str, Any], ...]:
        if self._terminal:
            reject(_PROTOCOL, "event.type", "event arrived after terminal event")
        metadata_model = event.metadata.get("model")
        if isinstance(metadata_model, str):
            if self.model is not None and self.model != metadata_model:
                reject(_PROTOCOL, "event.metadata.model", "model changed within stream")
            self.model = metadata_model
        if event.type is SemanticEventType.RESPONSE_STARTED:
            return ()
        if event.type is SemanticEventType.ERROR:
            self._pending_error = event.terminal or TerminalMetadata(
                error_code="upstream_error",
                error_message="Upstream stream failed",
                response_status="failed",
            )
            return ()
        if event.type is SemanticEventType.TERMINAL:
            return self._encode_terminal(event)
        if event.type is SemanticEventType.TOOL_ARGUMENTS_DELTA:
            self._capture_tool_delta(event)
            return ()
        if event.type is SemanticEventType.OUTPUT_ITEM and event.item is None:
            # Other runtimes expose output-item start/stop bookkeeping as semantic
            # lifecycle events. A tool-call completion is the one exception: it
            # closes the argument buffer that Gemini must expose as one JSON object.
            if event.metadata.get("output_item_done") is True and event.metadata.get(
                "output_item_type"
            ) in {"function_call", "custom_tool_call", "tool_use"}:
                return self._flush_tool_calls(self._tool_index(event))
            return ()
        if event.type is SemanticEventType.OUTPUT_ITEM and isinstance(event.item, ToolCall):
            self._capture_tool_item(event, event.item)
            if event.metadata.get("output_item_done") is True:
                return self._flush_tool_calls(self._tool_index(event))
            return ()
        if event.type is SemanticEventType.USAGE:
            if event.usage is None:
                reject(_PROTOCOL, "event.usage", "usage event requires Usage")
            # Usage values are snapshots; the latest one is emitted at the terminal.
            self._pending_usage = _encode_usage(event.usage)
            return ()
        payload: dict[str, Any] = {}
        self._put_model(payload)
        part = self._encode_part(event)
        if isinstance(event.item, ReasoningSummary):
            self._carried_signature = _carried_reasoning_signature(
                event.item, part, self._carried_signature
            )
        payload["candidates"] = [{"content": {"role": "model", "parts": [part]}, "index": 0}]
        return (payload,)

    def finish_eof(self) -> tuple[Mapping[str, Any], ...]:
        if self._terminal:
            return ()
        self._terminal = True
        return (
            {
                "error": {
                    "code": "unexpected_eof",
                    "message": "Semantic event stream ended before terminal event",
                }
            },
        )

    def _encode_part(self, event: SemanticEvent) -> dict[str, Any]:
        # Semantic output_index is the source output item or content block
        # position, not a Gemini candidate. Every encoded part belongs to the
        # one candidate this runtime emits, so the index is not a rejection key.
        if event.type is SemanticEventType.TEXT_DELTA:
            return {"text": event.delta or ""}
        if event.type is SemanticEventType.REASONING_DELTA:
            return {"text": event.delta or "", "thought": True}
        if event.type is not SemanticEventType.OUTPUT_ITEM or event.item is None:
            reject(_PROTOCOL, "event.type", f"unsupported event {event.type.value!r}")
        item = event.item
        if isinstance(item, TextContent):
            return {"text": item.text}
        if isinstance(item, ReasoningSummary):
            return _encode_reasoning_part(
                item,
                parameter="event.item",
                model=self._required_model(),
                encode_opaque_state=self.encode_opaque_state,
            )
        if isinstance(item, ToolCall):
            return _encode_function_call(
                item,
                parameter="event.item",
                model=self._required_model(),
                encode_opaque_state=self.encode_opaque_state,
            )
        if isinstance(item, ImageContent | FileContent):
            return _encode_data_part(item, parameter="event.item")
        if isinstance(item, RefusalContent):
            reject(_PROTOCOL, "event.item", "Gemini has no distinct refusal part")
        reject(_PROTOCOL, "event.item", f"unsupported output {type(item).__name__}")

    def _encode_terminal(self, event: SemanticEvent) -> tuple[Mapping[str, Any], ...]:
        terminal = (
            self._pending_error
            or event.terminal
            or TerminalMetadata(
                finish_reason="stop",
                response_status="completed",
            )
        )
        prefix: tuple[Mapping[str, Any], ...] = ()
        status_error = _terminal_status_error(terminal)
        if terminal.error_code is not None or terminal.error_message is not None:
            unexpected_eof = terminal.error_code == "unexpected_eof"
            payload: dict[str, Any] = {
                "error": {
                    "code": 502 if unexpected_eof else terminal.error_code or "upstream_error",
                    "message": terminal.error_message or "Upstream stream failed",
                    **(
                        {
                            "status": "INTERNAL",
                            "details": [{"reason": "unexpected_eof"}],
                        }
                        if unexpected_eof
                        else {}
                    ),
                }
            }
        elif status_error is not None:
            code, status, reason, message = status_error
            payload = {
                "error": {
                    "code": code,
                    "message": message,
                    "status": status,
                    "details": [{"reason": reason}],
                }
            }
        else:
            finish = _FINISH_FROM_SEMANTIC.get(terminal.finish_reason or "stop")
            if finish is None:
                reject(
                    _PROTOCOL,
                    "event.terminal.finish_reason",
                    f"unsupported reason {terminal.finish_reason!r}",
                )
            call_frames = self._flush_tool_calls()
            if call_frames:
                # Finish on the final function-call chunk, as Gemini itself does.
                *prefix_frames, last_frame = call_frames
                prefix = tuple(prefix_frames)
                payload = dict(last_frame)
            else:
                # Gemini chat helpers reject an empty parts list, but accept an
                # empty text part on the finishing chunk.
                payload = {"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}}]}
                self._put_model(payload)
            candidate = dict(payload["candidates"][0])
            candidate["finishReason"] = finish
            candidate["index"] = 0
            payload["candidates"] = [candidate]
            if self._pending_usage is not None:
                payload["usageMetadata"] = self._pending_usage
        self._terminal = True
        return (*prefix, payload)

    def _put_model(self, payload: dict[str, Any]) -> None:
        # Gemini responses identify the model per response object. In an SSE
        # stream each data frame is independently shaped like a response, so the
        # model belongs on usage and terminal frames as well as content frames.
        payload["modelVersion"] = self._required_model()

    def _capture_tool_item(self, event: SemanticEvent, item: ToolCall) -> None:
        index = self._tool_index(event)
        call_id = item.call_id or (event.item_id if isinstance(event.item_id, str) else None)
        pending = self._pending_tool_call(index, call_id, chat_index=event.output_index is None)
        if call_id:
            pending.call_id = call_id
        pending.name = item.name or pending.name
        pending.kind = item.kind
        pending.seed_arguments = item.arguments
        if item.opaque_state is not None:
            pending.opaque_state = item.opaque_state

    def _capture_tool_delta(self, event: SemanticEvent) -> None:
        index = self._tool_index(event)
        call_id = event.metadata.get("call_id")
        if not isinstance(call_id, str):
            call_id = event.item_id if isinstance(event.item_id, str) else None
        pending = self._pending_tool_call(index, call_id, chat_index=event.output_index is None)
        name = event.metadata.get("name")
        if call_id:
            pending.call_id = call_id
        if isinstance(name, str) and name:
            if pending.name is not None and pending.name != name:
                reject(_PROTOCOL, "event.metadata.name", "tool name changed within stream")
            pending.name = name
        output_item_type = event.metadata.get("output_item_type")
        if output_item_type == "custom_tool_call":
            pending.kind = "custom"
        elif output_item_type not in {None, "function_call", "tool_use"}:
            reject(
                _PROTOCOL,
                "event.metadata.output_item_type",
                f"unsupported tool call type {output_item_type!r}",
            )
        pending.argument_parts.append(event.delta or "")

    def _pending_tool_call(
        self,
        index: int,
        call_id: str | None,
        *,
        chat_index: bool,
    ) -> _PendingToolCall:
        if index in self._flushed_tool_calls:
            reject(_PROTOCOL, "event.output_index", "tool event arrived after completion")
        pending = self._active_tool_calls.get(index)
        if pending is not None and call_id and pending.call_id not in {None, call_id}:
            if not chat_index:
                # Responses/Messages output indices identify exactly one item.
                reject(_PROTOCOL, "event.item_id", "tool call ID changed within stream")
            # Chat upstreams may omit or reuse ``index`` for each new call, so a
            # new call ID is the only reliable boundary between their buffers.
            pending = None
        if pending is None:
            pending = _PendingToolCall(index=index)
            self._active_tool_calls[index] = pending
            self._pending_tool_calls.append(pending)
        return pending

    def _flush_tool_calls(
        self,
        index: int | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        selected = sorted(
            (
                pending
                for pending in self._pending_tool_calls
                if index is None or pending.index == index
            ),
            key=lambda pending: pending.index,
        )
        if not selected:
            return ()
        # Buffers are mutable dataclasses, so remove the selected ones by identity.
        selected_ids = {id(pending) for pending in selected}
        self._pending_tool_calls = [
            pending for pending in self._pending_tool_calls if id(pending) not in selected_ids
        ]

        parts = []
        for pending in selected:
            tool_index = pending.index
            self._active_tool_calls.pop(tool_index, None)
            if pending.kind != "function":
                reject(
                    _PROTOCOL,
                    f"event.tool_calls[{tool_index}].kind",
                    "Gemini supports function calls only",
                )
            if not pending.name:
                reject(
                    _PROTOCOL,
                    f"event.tool_calls[{tool_index}].name",
                    "tool call name is required",
                )
            arguments = self._tool_arguments(pending, tool_index)
            function_call = _encode_function_call(
                ToolCall(
                    call_id=pending.call_id or "",
                    name=pending.name,
                    arguments=arguments,
                    opaque_state=pending.opaque_state,
                ),
                parameter=f"event.tool_calls[{tool_index}]",
                model=self._required_model(),
                encode_opaque_state=self.encode_opaque_state,
            )
            if self._carried_signature is not None and "thoughtSignature" not in function_call:
                function_call["thoughtSignature"] = self._carried_signature
                self._carried_signature = None
            parts.append(function_call)
            self._flushed_tool_calls.add(tool_index)

        payload: dict[str, Any] = {
            "candidates": [{"content": {"role": "model", "parts": parts}, "index": 0}]
        }
        self._put_model(payload)
        return (payload,)

    @staticmethod
    def _tool_arguments(
        pending: _PendingToolCall,
        index: int,
    ) -> Mapping[str, Any]:
        if not pending.argument_parts:
            return pending.seed_arguments or {}
        raw_arguments = "".join(pending.argument_parts)
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as error:
            reject(
                _PROTOCOL,
                f"event.tool_calls[{index}].arguments",
                f"must contain valid JSON ({error.msg})",
            )
        if not isinstance(arguments, Mapping):
            reject(
                _PROTOCOL,
                f"event.tool_calls[{index}].arguments",
                "must contain a JSON object",
            )
        seeded = pending.seed_arguments
        if seeded and dict(seeded) != dict(arguments):
            reject(
                _PROTOCOL,
                f"event.tool_calls[{index}].arguments",
                "completed arguments do not match streamed deltas",
            )
        return arguments

    @staticmethod
    def _tool_index(event: SemanticEvent) -> int:
        index = event.output_index
        parameter = "event.output_index"
        if index is None:
            # Chat carries parallel call indices in metadata, unlike Responses/Messages.
            # Legacy Chat chunks keep the key even when the upstream omitted ``index``.
            index = event.metadata.get("tool_index")
            if index is None:
                index = 0
            parameter = "event.metadata.tool_index"
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            reject(_PROTOCOL, parameter, "tool output index must be non-negative")
        return index

    def _required_model(self) -> str:
        if not self.model:
            reject(_PROTOCOL, "event.metadata.model", "Gemini stream requires a model")
        return self.model


def _decode_request(
    payload: Mapping[str, Any],
    *,
    model: str,
    stream: bool,
    origin_provider: str | None,
    decode_opaque_state: OpaqueStateDecodeHook | None,
) -> SemanticRequest:
    body = require_mapping(payload, protocol=_PROTOCOL, parameter="request")
    reject_unknown_keys(body, _REQUEST_FIELDS, protocol=_PROTOCOL, parameter="")
    if "model" in body:
        injected_model = require_string(
            body.get("model"), protocol=_PROTOCOL, parameter="model", allow_empty=False
        )
        if injected_model != model:
            decode_reject(_PROTOCOL, "model", "body model conflicts with endpoint model")

    messages: list[SemanticMessage] = []
    system_instruction = body.get("systemInstruction")
    if system_instruction is not None:
        messages.append(_decode_system_instruction(system_instruction))

    prior_calls: dict[str, list[ToolCall]] = {}
    contents = body.get("contents")
    if contents is not None:
        raw_contents = require_list(contents, protocol=_PROTOCOL, parameter="contents")
        for content_index, raw_content in enumerate(raw_contents):
            decoded = _decode_content(
                raw_content,
                parameter=f"contents[{content_index}]",
                content_index=content_index,
                model=model,
                prior_calls=prior_calls,
                origin_provider=origin_provider,
                decode_opaque_state=decode_opaque_state,
            )
            messages.extend(decoded)

    generation = _decode_generation_config(body.get("generationConfig"))
    tool_choice = _decode_tool_config(body.get("toolConfig"))
    return SemanticRequest(
        model=model,
        input=tuple(_normalize_model_turns(messages)),
        tools=_decode_tools(body.get("tools")),
        stream=stream,
        max_output_tokens=generation["max_output_tokens"],
        temperature=generation["temperature"],
        top_p=generation["top_p"],
        top_k=generation["top_k"],
        candidate_count=generation["candidate_count"],
        frequency_penalty=generation["frequency_penalty"],
        presence_penalty=generation["presence_penalty"],
        stop_sequences=generation["stop_sequences"],
        tool_choice=tool_choice,
        reasoning=generation["reasoning"],
        structured_output=generation["structured_output"],
        response_mime_type=generation["response_mime_type"],
        explicit_fields=frozenset(
            set(body) | {f"generationConfig.{key}" for key in generation["explicit_fields"]}
        ),
    )


def _decode_system_instruction(value: object) -> SemanticMessage:
    content = require_mapping(value, protocol=_PROTOCOL, parameter="systemInstruction")
    reject_unknown_keys(content, _CONTENT_FIELDS, protocol=_PROTOCOL, parameter="systemInstruction")
    role = optional_string(
        content.get("role"), protocol=_PROTOCOL, parameter="systemInstruction.role"
    )
    if role not in {None, "system", "user"}:
        decode_reject(_PROTOCOL, "systemInstruction.role", "unsupported system role")
    parts = require_list(
        content.get("parts"), protocol=_PROTOCOL, parameter="systemInstruction.parts"
    )
    decoded = []
    for index, raw_part in enumerate(parts):
        path = f"systemInstruction.parts[{index}]"
        part = require_mapping(raw_part, protocol=_PROTOCOL, parameter=path)
        reject_unknown_keys(part, _PART_FIELDS, protocol=_PROTOCOL, parameter=path)
        present = _part_payload_fields(part)
        if (
            present != ["text"]
            or part.get("thought") is not None
            or part.get("thoughtSignature") is not None
            or part.get("mediaResolution") is not None
        ):
            decode_reject(_PROTOCOL, path, "system instructions support plain text parts only")
        decoded.append(
            TextContent(
                require_string(part.get("text"), protocol=_PROTOCOL, parameter=f"{path}.text")
            )
        )
    return SemanticMessage(role=MessageRole.SYSTEM, content=tuple(decoded))


def _decode_content(
    value: object,
    *,
    parameter: str,
    content_index: int,
    model: str,
    prior_calls: dict[str, list[ToolCall]],
    origin_provider: str | None,
    decode_opaque_state: OpaqueStateDecodeHook | None,
) -> tuple[SemanticMessage, ...]:
    content = require_mapping(value, protocol=_PROTOCOL, parameter=parameter)
    reject_unknown_keys(content, _CONTENT_FIELDS, protocol=_PROTOCOL, parameter=parameter)
    role_value = optional_string(
        content.get("role"), protocol=_PROTOCOL, parameter=f"{parameter}.role"
    )
    role_value = role_value or "user"
    if role_value not in {"user", "model"}:
        decode_reject(_PROTOCOL, f"{parameter}.role", "must be user or model")
    role = MessageRole.USER if role_value == "user" else MessageRole.ASSISTANT
    raw_parts = require_list(
        content.get("parts"), protocol=_PROTOCOL, parameter=f"{parameter}.parts"
    )
    messages: list[SemanticMessage] = []
    pending: list[Any] = []

    def flush() -> None:
        if pending:
            messages.append(SemanticMessage(role=role, content=tuple(pending)))
            pending.clear()

    for part_index, raw_part in enumerate(raw_parts):
        path = f"{parameter}.parts[{part_index}]"
        part = require_mapping(raw_part, protocol=_PROTOCOL, parameter=path)
        reject_unknown_keys(part, _PART_FIELDS, protocol=_PROTOCOL, parameter=path)
        payload_fields = _part_payload_fields(part)
        if len(payload_fields) != 1:
            decode_reject(
                _PROTOCOL,
                path,
                "part must contain exactly one of text, functionCall, functionResponse, "
                "inlineData, or fileData",
            )
        payload_field = payload_fields[0]
        if part.get("mediaResolution") is not None and payload_field in {"text", "functionCall"}:
            decode_reject(_PROTOCOL, f"{path}.mediaResolution", "requires a media part")
        thought = optional_bool(
            part.get("thought"), protocol=_PROTOCOL, parameter=f"{path}.thought"
        )
        signature = optional_string(
            part.get("thoughtSignature"),
            protocol=_PROTOCOL,
            parameter=f"{path}.thoughtSignature",
        )
        item_id = f"gemini-part-{content_index}-{part_index}"
        if payload_field == "text":
            text = require_string(part.get("text"), protocol=_PROTOCOL, parameter=f"{path}.text")
            if thought:
                if role is not MessageRole.ASSISTANT:
                    decode_reject(_PROTOCOL, path, "thought text requires model role")
                pending.append(
                    ReasoningSummary(
                        text=text,
                        opaque_state=_opaque_state(
                            signature,
                            item_id=item_id,
                            model=model,
                            origin_provider=origin_provider,
                            decode_opaque_state=decode_opaque_state,
                            parameter=path,
                        ),
                    )
                )
            else:
                if signature is not None:
                    if role is not MessageRole.ASSISTANT:
                        decode_reject(
                            _PROTOCOL,
                            f"{path}.thoughtSignature",
                            "signature requires a model part",
                        )
                    # Gemini 3 signs a turn without function calls on its last
                    # part, and clients that drop thought parts may move a
                    # signature onto text. It is the reasoning state of that step.
                    state = _opaque_state(
                        signature,
                        item_id=item_id,
                        model=model,
                        origin_provider=origin_provider,
                        decode_opaque_state=decode_opaque_state,
                        parameter=path,
                    )
                    if state is not None:
                        pending.append(ReasoningSummary("", opaque_state=state))
                pending.append(TextContent(text))
        elif payload_field == "functionCall":
            if role is not MessageRole.ASSISTANT:
                decode_reject(_PROTOCOL, path, "functionCall requires model role")
            state = _opaque_state(
                signature,
                item_id=item_id,
                model=model,
                origin_provider=origin_provider,
                decode_opaque_state=decode_opaque_state,
                parameter=path,
            )
            foreign_reasoning = _is_foreign_state(state)
            call = _decode_function_call(
                part.get("functionCall"),
                parameter=f"{path}.functionCall",
                generated_id=f"gemini-call-{content_index}-{part_index}",
                opaque_state=None if foreign_reasoning else state,
            )
            if thought is not None:
                decode_reject(_PROTOCOL, f"{path}.thought", "is not valid on functionCall")
            if foreign_reasoning:
                # Like Gemini's own signatures, an RM capsule on a functionCall is
                # the reasoning state of that step. It is copied there because
                # clients such as gemini-cli drop thought parts from history.
                pending.append(ReasoningSummary("", opaque_state=state))
            pending.append(call)
            prior_calls.setdefault(call.name, []).append(call)
        elif payload_field == "functionResponse":
            # A functionResponse is a tool result whatever content role carries it;
            # Gemini accepts it in a "model" content, which Antigravity sends.
            if thought is not None or signature is not None:
                decode_reject(_PROTOCOL, path, "functionResponse cannot carry thought metadata")
            flush()
            name, result, matched = _decode_function_response(
                part.get("functionResponse"),
                parameter=f"{path}.functionResponse",
                prior_calls=prior_calls,
                resolution=_decode_resolution(part, parameter=path),
            )
            # A matched call already carries the function name. Keeping it on
            # the message too would make the tool result unrepresentable on
            # transports whose tool outputs have no message metadata.
            messages.append(
                SemanticMessage(
                    role=MessageRole.TOOL,
                    name=None if matched else name,
                    content=(result,),
                )
            )
        else:
            if thought is not None or signature is not None:
                decode_reject(_PROTOCOL, path, f"{payload_field} cannot carry thought metadata")
            media = _decode_data_part(part, parameter=path)
            if isinstance(media, ImageContent) and media.filename is not None:
                decode_reject(
                    _PROTOCOL,
                    f"{path}.{payload_field}.displayName",
                    "image names require a function response",
                )
            pending.append(media)
    flush()
    if not messages:
        messages.append(SemanticMessage(role=role, content=()))
    return tuple(messages)


def _is_foreign_state(state: OpaqueState | None) -> bool:
    """Whether opaque state came from an RM capsule rather than a Gemini upstream."""
    return state is not None and state.origin_protocol is not _PROTOCOL


def _normalize_model_turns(messages: list[SemanticMessage]) -> list[SemanticMessage]:
    """Rejoin model turns that Gemini clients replay in pieces.

    google-genai chat sessions replay one model content per streamed chunk, so
    consecutive model contents form one assistant turn. Within a turn, the
    stream's thought text precedes the signature-only part that carries the
    sealed provider state, and the first functionCall may repeat that state.
    """
    merged: list[SemanticMessage] = []
    for message in messages:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.role is MessageRole.ASSISTANT
            and message.role is MessageRole.ASSISTANT
        ):
            merged[-1] = SemanticMessage(
                role=MessageRole.ASSISTANT,
                content=(*previous.content, *message.content),
            )
        else:
            merged.append(message)
    return [
        _normalize_model_turn(message) if message.role is MessageRole.ASSISTANT else message
        for message in merged
    ]


def _normalize_model_turn(message: SemanticMessage) -> SemanticMessage:
    parts: list[Any] = []
    seen_states: list[OpaqueState] = []
    for part in message.content:
        state = part.opaque_state if isinstance(part, ReasoningSummary) else None
        if isinstance(part, ReasoningSummary) and state is not None and _is_foreign_state(state):
            if state in seen_states:
                if not part.text:
                    # The functionCall copy of a state already restored from
                    # its thought part.
                    continue
            elif not part.text:
                # Rejoin streamed thought text with its signature-only carrier.
                texts: list[str] = []
                while (
                    parts
                    and isinstance(parts[-1], ReasoningSummary)
                    and parts[-1].opaque_state is None
                ):
                    texts.append(parts.pop().text)
                part = ReasoningSummary("".join(reversed(texts)), opaque_state=state)
            seen_states.append(state)
        parts.append(part)
    # A stream finishes on an empty text part, which chat helpers replay verbatim.
    meaningful = [part for part in parts if not (isinstance(part, TextContent) and not part.text)]
    return SemanticMessage(role=message.role, content=tuple(meaningful or parts))


def history_for_model(request: SemanticRequest, model: str) -> SemanticRequest:
    """Keep visible history and only the selected model's Chat reasoning.

    A signature can arrive on a later chunk than its thought text, or on
    a function call. Filter the reassembled turn so unsigned fragments of
    the discarded thought cannot become plain reasoning_content.
    """
    history = []
    for item in request.input:
        if not isinstance(item, SemanticMessage) or item.role is not MessageRole.ASSISTANT:
            history.append(item)
            continue
        if not any(
            isinstance(part, ReasoningSummary)
            and part.opaque_state is not None
            and part.opaque_state.origin_protocol is WireProtocol.OPENAI_CHAT
            and part.opaque_state.origin_model != model
            for part in item.content
        ):
            history.append(item)
            continue
        visible = tuple(
            part
            for part in item.content
            if not isinstance(part, ReasoningSummary)
            or (
                part.opaque_state is not None
                and (
                    part.opaque_state.origin_protocol is not WireProtocol.OPENAI_CHAT
                    or part.opaque_state.origin_model == model
                )
            )
        )
        if visible:
            history.append(replace(item, content=visible))
    return replace(request, input=tuple(history))


def _part_payload_fields(part: Mapping[str, Any]) -> list[str]:
    return [
        name
        for name in ("text", "functionCall", "functionResponse", "inlineData", "fileData")
        if part.get(name) is not None
    ]


def _opaque_state(
    signature: str | None,
    *,
    item_id: str,
    model: str,
    origin_provider: str | None,
    decode_opaque_state: OpaqueStateDecodeHook | None,
    parameter: str,
) -> OpaqueState | None:
    if signature is None:
        return None
    signature = _unwrap_reasoning_capsule(signature)
    if signature in _GEMINI_PLACEHOLDER_SIGNATURES:
        return None
    if is_reasoning_capsule_carrier(signature):
        if decode_opaque_state is None:
            decode_reject(
                _PROTOCOL,
                parameter,
                "Router-Maestro reasoning capsule requires decoder context",
            )
        try:
            state = decode_opaque_state(
                signature,
                protocol=_PROTOCOL,
                model=model,
                item_id=item_id,
            )
        except ValueError:
            decode_reject(_PROTOCOL, parameter, "invalid Router-Maestro reasoning capsule")
        if not isinstance(state, OpaqueState):
            decode_reject(_PROTOCOL, parameter, "capsule decoder returned invalid state")
        return state
    return OpaqueState(
        origin_protocol=_PROTOCOL,
        origin_provider=origin_provider,
        origin_model=model,
        item_id=item_id,
        blob=signature,
    )


def _decode_function_call(
    value: object,
    *,
    parameter: str,
    generated_id: str,
    opaque_state: OpaqueState | None,
) -> ToolCall:
    call = require_mapping(value, protocol=_PROTOCOL, parameter=parameter)
    reject_unknown_keys(
        call,
        frozenset({"id", "name", "args"}),
        protocol=_PROTOCOL,
        parameter=parameter,
    )
    explicit_id = optional_string(call.get("id"), protocol=_PROTOCOL, parameter=f"{parameter}.id")
    arguments = call.get("args", {})
    arguments = require_mapping(arguments, protocol=_PROTOCOL, parameter=f"{parameter}.args")
    # Gemini IDs correlate calls/results; they are not Responses output-item IDs.
    return ToolCall(
        call_id=explicit_id or generated_id,
        name=require_string(
            call.get("name"),
            protocol=_PROTOCOL,
            parameter=f"{parameter}.name",
            allow_empty=False,
        ),
        arguments=arguments,
        opaque_state=opaque_state,
    )


def _decode_function_response(
    value: object,
    *,
    parameter: str,
    prior_calls: dict[str, list[ToolCall]],
    resolution: str | None,
) -> tuple[str, ToolResult, bool]:
    """Decode one result and report whether it consumed a prior same-name call."""
    response = require_mapping(value, protocol=_PROTOCOL, parameter=parameter)
    reject_unknown_keys(
        response,
        frozenset({"id", "name", "response", "parts"}),
        protocol=_PROTOCOL,
        parameter=parameter,
    )
    name = require_string(
        response.get("name"),
        protocol=_PROTOCOL,
        parameter=f"{parameter}.name",
        allow_empty=False,
    )
    call_id = optional_string(response.get("id"), protocol=_PROTOCOL, parameter=f"{parameter}.id")
    matched = False
    if call_id is None:
        matches = prior_calls.get(name, [])
        if len(matches) != 1:
            decode_reject(
                _PROTOCOL,
                f"{parameter}.id",
                "missing id requires exactly one prior matching functionCall; "
                f"found {len(matches)}",
            )
        call_id = matches.pop().call_id
        matched = True
    else:
        matches = prior_calls.get(name, [])
        for index, call in enumerate(matches):
            if call.call_id == call_id:
                matches.pop(index)
                matched = True
                break
    structured = require_mapping(
        response.get("response", {}),
        protocol=_PROTOCOL,
        parameter=f"{parameter}.response",
    )
    attachments: list[ImageContent | FileContent] = []
    raw_parts = response.get("parts")
    parts = (
        require_list(raw_parts, protocol=_PROTOCOL, parameter=f"{parameter}.parts")
        if raw_parts is not None
        else ()
    )
    for index, raw_part in enumerate(parts):
        path = f"{parameter}.parts[{index}]"
        part = require_mapping(raw_part, protocol=_PROTOCOL, parameter=path)
        reject_unknown_keys(part, _MEDIA_FIELDS, protocol=_PROTOCOL, parameter=path)
        attachments.append(_decode_data_part(part, parameter=path))
    if resolution is not None and not attachments:
        decode_reject(_PROTOCOL, f"{parameter}.parts", "mediaResolution requires media")
    is_error = set(structured) == {"error"}
    return (
        name,
        ToolResult(
            call_id=call_id,
            content=tuple(attachments),
            structured_content=structured,
            is_error=is_error,
            media_resolution=resolution,
        ),
        matched,
    )


def _decode_resolution(part: Mapping[str, Any], *, parameter: str) -> str | None:
    value = part.get("mediaResolution")
    if value is None:
        return None
    path = f"{parameter}.mediaResolution"
    resolution = require_mapping(value, protocol=_PROTOCOL, parameter=path)
    reject_unknown_keys(resolution, frozenset({"level"}), protocol=_PROTOCOL, parameter=path)
    level = require_string(resolution.get("level"), protocol=_PROTOCOL, parameter=f"{path}.level")
    if level not in _MEDIA_LEVELS:
        decode_reject(_PROTOCOL, f"{path}.level", "unsupported media resolution")
    return level.removeprefix("MEDIA_RESOLUTION_").lower()


def _decode_data_part(part: Mapping[str, Any], *, parameter: str) -> ImageContent | FileContent:
    inline = part.get("inlineData") is not None
    if inline == (part.get("fileData") is not None):
        decode_reject(_PROTOCOL, parameter, "expected exactly one of inlineData or fileData")
    field = "inlineData" if inline else "fileData"
    source_field = "data" if inline else "fileUri"
    path = f"{parameter}.{field}"
    data = require_mapping(part[field], protocol=_PROTOCOL, parameter=path)
    reject_unknown_keys(
        data,
        frozenset({"mimeType", source_field, "displayName"}),
        protocol=_PROTOCOL,
        parameter=path,
    )
    media_type = None
    if inline or data.get("mimeType") is not None:
        media_type = require_string(
            data.get("mimeType"),
            protocol=_PROTOCOL,
            parameter=f"{path}.mimeType",
            allow_empty=False,
        )
    source = require_string(
        data.get(source_field),
        protocol=_PROTOCOL,
        parameter=f"{path}.{source_field}",
        allow_empty=inline,
    )
    filename = optional_string(
        data.get("displayName"), protocol=_PROTOCOL, parameter=f"{path}.displayName"
    )
    content_type = ImageContent if media_type and media_type.startswith("image/") else FileContent
    return content_type(
        source=source,
        filename=filename,
        media_type=media_type,
        source_kind="inline_data" if inline else "file_uri",
        detail=_decode_resolution(part, parameter=parameter),
    )


def _decode_tools(value: object) -> tuple[ToolDefinition, ...]:
    if value is None:
        return ()
    raw_tools = require_list(value, protocol=_PROTOCOL, parameter="tools")
    result = []
    for tool_index, raw_tool in enumerate(raw_tools):
        path = f"tools[{tool_index}]"
        tool = require_mapping(raw_tool, protocol=_PROTOCOL, parameter=path)
        reject_unknown_keys(
            tool,
            frozenset({"functionDeclarations"}),
            protocol=_PROTOCOL,
            parameter=path,
        )
        declarations = require_list(
            tool.get("functionDeclarations"),
            protocol=_PROTOCOL,
            parameter=f"{path}.functionDeclarations",
        )
        if not declarations:
            decode_reject(
                _PROTOCOL,
                f"{path}.functionDeclarations",
                "must contain at least one function",
            )
        for declaration_index, raw_declaration in enumerate(declarations):
            declaration_path = f"{path}.functionDeclarations[{declaration_index}]"
            declaration = require_mapping(
                raw_declaration, protocol=_PROTOCOL, parameter=declaration_path
            )
            reject_unknown_keys(
                declaration,
                frozenset({"name", "description", "parameters", "parametersJsonSchema"}),
                protocol=_PROTOCOL,
                parameter=declaration_path,
            )
            parameters = declaration.get("parameters")
            json_schema = declaration.get("parametersJsonSchema")
            if parameters is not None and json_schema is not None:
                decode_reject(
                    _PROTOCOL,
                    declaration_path,
                    "parameters and parametersJsonSchema are mutually exclusive",
                )
            schema = parameters if parameters is not None else json_schema
            if schema is None:
                schema = {"type": "object", "properties": {}}
            schema = require_mapping(
                schema, protocol=_PROTOCOL, parameter=f"{declaration_path}.parameters"
            )
            result.append(
                ToolDefinition(
                    name=require_string(
                        declaration.get("name"),
                        protocol=_PROTOCOL,
                        parameter=f"{declaration_path}.name",
                        allow_empty=False,
                    ),
                    description=optional_string(
                        declaration.get("description"),
                        protocol=_PROTOCOL,
                        parameter=f"{declaration_path}.description",
                    ),
                    input_schema=_normalize_schema_types(schema),
                )
            )
    return tuple(result)


def _normalize_schema_types(value: object) -> Any:
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if key == "type" and isinstance(item, str):
                if item.upper() == "TYPE_UNSPECIFIED":
                    continue
                result[key] = item.lower()
            elif key == "properties" and isinstance(item, Mapping):
                result[key] = {
                    name: _normalize_schema_types(schema) for name, schema in item.items()
                }
            elif key in {"items", "additionalProperties", "not"}:
                result[key] = _normalize_schema_types(item)
            elif key in {"anyOf", "oneOf", "allOf"} and isinstance(item, list | tuple):
                result[key] = [_normalize_schema_types(schema) for schema in item]
            else:
                result[key] = thaw_json(item)
        return result
    if isinstance(value, list | tuple):
        return [_normalize_schema_types(item) for item in value]
    return value


def _decode_tool_config(value: object) -> ToolChoice | None:
    if value is None:
        return None
    config = require_mapping(value, protocol=_PROTOCOL, parameter="toolConfig")
    reject_unknown_keys(
        config,
        frozenset({"functionCallingConfig"}),
        protocol=_PROTOCOL,
        parameter="toolConfig",
    )
    calling = require_mapping(
        config.get("functionCallingConfig"),
        protocol=_PROTOCOL,
        parameter="toolConfig.functionCallingConfig",
    )
    reject_unknown_keys(
        calling,
        frozenset({"mode", "allowedFunctionNames"}),
        protocol=_PROTOCOL,
        parameter="toolConfig.functionCallingConfig",
    )
    mode = require_string(
        calling.get("mode"),
        protocol=_PROTOCOL,
        parameter="toolConfig.functionCallingConfig.mode",
    ).upper()
    allowed = _decode_string_list(
        calling.get("allowedFunctionNames"),
        "toolConfig.functionCallingConfig.allowedFunctionNames",
    )
    if mode == "VALIDATED":
        decode_reject(
            _PROTOCOL,
            "toolConfig.functionCallingConfig.mode",
            "VALIDATED has no exact cross-protocol mapping",
        )
    if mode == "AUTO":
        if allowed:
            decode_reject(
                _PROTOCOL,
                "toolConfig.functionCallingConfig.allowedFunctionNames",
                f"cannot preserve an allowlist with mode {mode}",
            )
        return ToolChoice("auto")
    if mode == "NONE":
        if allowed:
            decode_reject(
                _PROTOCOL,
                "toolConfig.functionCallingConfig.allowedFunctionNames",
                "cannot combine an allowlist with NONE",
            )
        return ToolChoice("none")
    if mode == "ANY":
        if len(allowed) == 1:
            return ToolChoice("function", name=allowed[0])
        if not allowed:
            return ToolChoice("required")
        decode_reject(
            _PROTOCOL,
            "toolConfig.functionCallingConfig.allowedFunctionNames",
            "semantic tool choice cannot preserve multiple allowed names",
        )
    decode_reject(
        _PROTOCOL,
        "toolConfig.functionCallingConfig.mode",
        f"unsupported mode {mode!r}",
    )


def _decode_generation_config(value: object) -> dict[str, Any]:
    result: dict[str, Any] = {
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "max_output_tokens": None,
        "stop_sequences": (),
        "candidate_count": None,
        "response_mime_type": None,
        "frequency_penalty": None,
        "presence_penalty": None,
        "reasoning": None,
        "structured_output": None,
        "explicit_fields": frozenset(),
    }
    if value is None:
        return result
    config = require_mapping(value, protocol=_PROTOCOL, parameter="generationConfig")
    reject_unknown_keys(
        config, _GENERATION_FIELDS, protocol=_PROTOCOL, parameter="generationConfig"
    )
    result.update(
        temperature=optional_number(
            config.get("temperature"),
            protocol=_PROTOCOL,
            parameter="generationConfig.temperature",
        ),
        top_p=optional_number(
            config.get("topP"), protocol=_PROTOCOL, parameter="generationConfig.topP"
        ),
        top_k=optional_int(
            config.get("topK"), protocol=_PROTOCOL, parameter="generationConfig.topK"
        ),
        max_output_tokens=optional_int(
            config.get("maxOutputTokens"),
            protocol=_PROTOCOL,
            parameter="generationConfig.maxOutputTokens",
        ),
        stop_sequences=_decode_string_list(
            config.get("stopSequences"), "generationConfig.stopSequences"
        ),
        candidate_count=optional_int(
            config.get("candidateCount"),
            protocol=_PROTOCOL,
            parameter="generationConfig.candidateCount",
        ),
        response_mime_type=optional_string(
            config.get("responseMimeType"),
            protocol=_PROTOCOL,
            parameter="generationConfig.responseMimeType",
        ),
        frequency_penalty=optional_number(
            config.get("frequencyPenalty"),
            protocol=_PROTOCOL,
            parameter="generationConfig.frequencyPenalty",
        ),
        presence_penalty=optional_number(
            config.get("presencePenalty"),
            protocol=_PROTOCOL,
            parameter="generationConfig.presencePenalty",
        ),
        reasoning=_decode_thinking_config(config.get("thinkingConfig")),
        explicit_fields=frozenset(config),
    )
    if result["candidate_count"] not in {None, 1}:
        decode_reject(
            _PROTOCOL,
            "generationConfig.candidateCount",
            "must equal 1",
        )
    response_schema = config.get("responseSchema")
    response_json_schema = config.get("responseJsonSchema")
    if response_schema is not None and response_json_schema is not None:
        decode_reject(
            _PROTOCOL,
            "generationConfig",
            "responseSchema and responseJsonSchema are mutually exclusive",
        )
    schema = response_json_schema if response_json_schema is not None else response_schema
    if schema is not None:
        schema = require_mapping(
            schema,
            protocol=_PROTOCOL,
            parameter=(
                "generationConfig.responseJsonSchema"
                if response_json_schema is not None
                else "generationConfig.responseSchema"
            ),
        )
        result["structured_output"] = {
            "type": "json_schema",
            "schema": _normalize_schema_types(schema),
        }
    for name in ("top_k", "max_output_tokens", "candidate_count"):
        number = result[name]
        if number is not None and number < 0:
            field = {
                "top_k": "topK",
                "max_output_tokens": "maxOutputTokens",
                "candidate_count": "candidateCount",
            }[name]
            decode_reject(_PROTOCOL, f"generationConfig.{field}", "cannot be negative")
    return result


def _decode_thinking_config(value: object) -> ReasoningConfig | None:
    if value is None:
        return None
    config = require_mapping(value, protocol=_PROTOCOL, parameter="generationConfig.thinkingConfig")
    reject_unknown_keys(
        config,
        frozenset({"thinkingBudget", "includeThoughts", "thinkingLevel"}),
        protocol=_PROTOCOL,
        parameter="generationConfig.thinkingConfig",
    )
    budget = optional_int(
        config.get("thinkingBudget"),
        protocol=_PROTOCOL,
        parameter="generationConfig.thinkingConfig.thinkingBudget",
    )
    include = optional_bool(
        config.get("includeThoughts"),
        protocol=_PROTOCOL,
        parameter="generationConfig.thinkingConfig.includeThoughts",
    )
    level = optional_string(
        config.get("thinkingLevel"),
        protocol=_PROTOCOL,
        parameter="generationConfig.thinkingConfig.thinkingLevel",
    )
    if level is not None:
        # Gemini 3 replaces the token budget with a level; the API rejects both.
        if budget is not None:
            decode_reject(
                _PROTOCOL,
                "generationConfig.thinkingConfig",
                "thinkingBudget and thinkingLevel are mutually exclusive",
            )
        normalized = level.lower()
        if normalized == "thinking_level_unspecified":
            return ReasoningConfig(enabled=True if include is True else None)
        # Accept every router effort tier so a newly added Gemini level that
        # matches one (such as XHIGH) does not fail before provider I/O.
        if normalized not in VALID_EFFORTS:
            decode_reject(
                _PROTOCOL,
                "generationConfig.thinkingConfig.thinkingLevel",
                f"unsupported level {level!r}",
            )
        # A level is an effort tier, like Chat reasoning_effort.
        return ReasoningConfig(enabled=True if include is True else None, effort=normalized)
    if budget is not None and budget < -1:
        decode_reject(
            _PROTOCOL,
            "generationConfig.thinkingConfig.thinkingBudget",
            "must be -1, 0, or positive",
        )
    if budget == 0:
        if include is True:
            decode_reject(
                _PROTOCOL,
                "generationConfig.thinkingConfig",
                "disabled thinking cannot include thoughts",
            )
        return ReasoningConfig(enabled=False)
    if budget == -1:
        return ReasoningConfig(enabled=True, effort="adaptive")
    return ReasoningConfig(
        enabled=True if include is True or budget is not None else None,
        budget_tokens=budget,
    )


def _decode_string_list(value: object, parameter: str) -> tuple[str, ...]:
    if value is None:
        return ()
    items = require_list(value, protocol=_PROTOCOL, parameter=parameter)
    return tuple(
        require_string(item, protocol=_PROTOCOL, parameter=f"{parameter}[{index}]")
        for index, item in enumerate(items)
    )


def _encode_request(
    request: SemanticRequest,
    *,
    encode_opaque_state: OpaqueStateEncodeHook | None,
) -> dict[str, Any]:
    if request.provider_extensions:
        key = sorted(request.provider_extensions)[0]
        reject(_PROTOCOL, key, "provider extension is not portable")
    for name, value in (
        ("parallel_tool_calls", request.parallel_tool_calls),
        ("user", request.user),
        ("service_tier", request.service_tier),
    ):
        if value is not None:
            reject(_PROTOCOL, name, "field is not supported by Gemini")
    if request.metadata:
        key = sorted(request.metadata)[0]
        reject(_PROTOCOL, f"metadata.{key}", "Gemini requests lack metadata")

    system_messages: list[SemanticMessage] = []
    conversation: list[SemanticMessage | object] = []
    seen_conversation = False
    for index, item in enumerate(request.input):
        if isinstance(item, SemanticMessage) and item.role is MessageRole.SYSTEM:
            if seen_conversation:
                reject(
                    _PROTOCOL,
                    f"input[{index}]",
                    "Gemini system instructions must precede conversation content",
                )
            system_messages.append(item)
        else:
            seen_conversation = True
            conversation.append(item)

    call_names = _collect_call_names(conversation)
    payload: dict[str, Any] = {
        "contents": [
            _encode_content(
                item,
                parameter=f"input[{index}]",
                model=request.model,
                call_names=call_names,
                encode_opaque_state=encode_opaque_state,
            )
            for index, item in enumerate(conversation)
        ]
    }
    if system_messages:
        payload["systemInstruction"] = _encode_system_instruction(system_messages)
    if request.tools or "tools" in request.explicit_fields:
        payload["tools"] = [_encode_tools(request.tools)] if request.tools else []
    tool_config = _encode_tool_config(request.tool_choice)
    if tool_config is not None:
        payload["toolConfig"] = tool_config
    generation = _encode_generation_config(request)
    if generation or "generationConfig" in request.explicit_fields:
        payload["generationConfig"] = generation
    return payload


def _collect_call_names(items: list[SemanticMessage | object]) -> dict[str, str]:
    names: dict[str, str] = {}
    for item in items:
        parts = item.content if isinstance(item, SemanticMessage) else (item,)
        for part in parts:
            if not isinstance(part, ToolCall):
                continue
            existing = names.get(part.call_id)
            if existing is not None and existing != part.name:
                reject(
                    _PROTOCOL,
                    "input",
                    f"call id {part.call_id!r} is reused by multiple function names",
                )
            names[part.call_id] = part.name
    return names


def _encode_system_instruction(messages: list[SemanticMessage]) -> dict[str, Any]:
    parts = []
    for message_index, message in enumerate(messages):
        if message.name is not None or message.item_id is not None or message.status is not None:
            reject(
                _PROTOCOL,
                f"systemInstruction[{message_index}]",
                "system message metadata is not supported",
            )
        for part_index, part in enumerate(message.content):
            if not isinstance(part, TextContent):
                reject(
                    _PROTOCOL,
                    f"systemInstruction[{message_index}].content[{part_index}]",
                    "system instructions support text only",
                )
            parts.append({"text": part.text})
    return {"parts": parts}


def _encode_content(
    item: object,
    *,
    parameter: str,
    model: str,
    call_names: Mapping[str, str],
    encode_opaque_state: OpaqueStateEncodeHook | None,
) -> dict[str, Any]:
    if isinstance(item, ToolCall):
        item = SemanticMessage(role=MessageRole.ASSISTANT, content=(item,))
    elif isinstance(item, ToolResult):
        item = SemanticMessage(role=MessageRole.TOOL, content=(item,))
    elif isinstance(item, TextContent | ImageContent | FileContent):
        item = SemanticMessage(role=MessageRole.USER, content=(item,))
    elif isinstance(item, ReasoningSummary | RefusalContent):
        item = SemanticMessage(role=MessageRole.ASSISTANT, content=(item,))
    if not isinstance(item, SemanticMessage):
        reject(_PROTOCOL, parameter, f"unsupported input item {type(item).__name__}")
    if item.item_id is not None or item.status is not None:
        reject(_PROTOCOL, parameter, "Gemini contents cannot carry item metadata")
    if item.role is MessageRole.SYSTEM:
        reject(_PROTOCOL, parameter, "system instructions must use systemInstruction")
    role = "model" if item.role is MessageRole.ASSISTANT else "user"
    parts = []
    for index, part in enumerate(item.content):
        path = f"{parameter}.content[{index}]"
        if isinstance(part, TextContent):
            parts.append({"text": part.text})
        elif isinstance(part, ImageContent | FileContent):
            if role != "user":
                reject(_PROTOCOL, path, "binary/file input requires user role")
            parts.append(_encode_data_part(part, parameter=path))
        elif isinstance(part, ToolCall):
            if role != "model":
                reject(_PROTOCOL, path, "functionCall requires assistant role")
            parts.append(
                _encode_function_call(
                    part,
                    parameter=path,
                    model=model,
                    encode_opaque_state=encode_opaque_state,
                )
            )
        elif isinstance(part, ToolResult):
            if role != "user":
                reject(_PROTOCOL, path, "functionResponse requires tool/user role")
            name = item.name or call_names.get(part.call_id)
            if not name:
                reject(
                    _PROTOCOL,
                    f"{path}.name",
                    "function response needs message.name or a prior matching call",
                )
            parts.append(_encode_function_response(part, name=name, parameter=path))
        elif isinstance(part, ReasoningSummary):
            if role != "model":
                reject(_PROTOCOL, path, "thought requires assistant role")
            parts.append(
                _encode_reasoning_part(
                    part,
                    parameter=path,
                    model=model,
                    encode_opaque_state=encode_opaque_state,
                )
            )
        elif isinstance(part, RefusalContent):
            reject(_PROTOCOL, path, "Gemini has no distinct refusal content block")
        else:  # pragma: no cover - closed semantic union
            reject(_PROTOCOL, path, f"unsupported content {type(part).__name__}")
    result: dict[str, Any] = {"role": role, "parts": parts}
    return result


def _encode_resolution(detail: str, *, parameter: str) -> dict[str, str]:
    level = f"MEDIA_RESOLUTION_{detail.upper()}"
    if level not in _MEDIA_LEVELS:
        reject(_PROTOCOL, parameter, "unsupported media resolution")
    return {"level": level}


def _encode_data_part(
    part: ImageContent | FileContent,
    *,
    parameter: str,
) -> dict[str, Any]:
    source_kind = part.source_kind
    if source_kind is None:
        if isinstance(part.source, bytes):
            source_kind = "inline_data"
        else:
            reject(_PROTOCOL, f"{parameter}.source_kind", "string data source is ambiguous")
    if source_kind in {"inline_data", "base64"}:
        if part.media_type is None:
            reject(_PROTOCOL, f"{parameter}.media_type", "inlineData requires a MIME type")
        data = (
            base64.b64encode(part.source).decode("ascii")
            if isinstance(part.source, bytes)
            else part.source
        )
        field = "inlineData"
        value = {"data": data}
    elif source_kind in {"file_uri", "url"}:
        if isinstance(part.source, bytes):
            reject(_PROTOCOL, parameter, "fileData URI must be text")
        field = "fileData"
        value = {"fileUri": part.source}
    else:
        reject(_PROTOCOL, f"{parameter}.source_kind", f"unsupported kind {source_kind!r}")
    if part.media_type is not None:
        value["mimeType"] = part.media_type
    if part.filename is not None:
        value["displayName"] = part.filename
    encoded = {field: value}
    if part.detail is not None and part.detail != "auto":
        encoded["mediaResolution"] = _encode_resolution(
            part.detail, parameter=f"{parameter}.detail"
        )
    return encoded


def _encode_function_call(
    call: ToolCall,
    *,
    parameter: str,
    model: str,
    encode_opaque_state: OpaqueStateEncodeHook | None,
) -> dict[str, Any]:
    if call.kind != "function":
        reject(_PROTOCOL, f"{parameter}.kind", "Gemini supports function calls only")
    if call.namespace is not None:
        reject(_PROTOCOL, f"{parameter}.namespace", "Gemini calls lack namespaces")
    function_call: dict[str, Any] = {
        "name": call.name,
        "args": thaw_json(call.arguments),
    }
    if call.call_id:
        function_call["id"] = call.call_id
    payload: dict[str, Any] = {"functionCall": function_call}
    if call.opaque_state is not None:
        payload["thoughtSignature"] = _encode_opaque_blob(
            call.opaque_state,
            parameter=parameter,
            model=model,
            encode_opaque_state=encode_opaque_state,
        )
    return payload


def _encode_function_response(
    result: ToolResult,
    *,
    name: str,
    parameter: str,
) -> dict[str, Any]:
    if result.kind != "function":
        reject(
            _PROTOCOL,
            f"{parameter}.kind",
            f"unsupported tool result kind {result.kind!r}",
        )
    if result.namespace is not None:
        reject(
            _PROTOCOL,
            f"{parameter}.namespace",
            "Gemini function responses lack namespaces",
        )
    texts = []
    attachments = []
    for index, part in enumerate(result.content):
        path = f"{parameter}.content[{index}]"
        if isinstance(part, ImageContent | FileContent):
            attachments.append(_encode_data_part(part, parameter=path))
        elif isinstance(part, TextContent):
            if result.structured_content is not None or attachments:
                reject(
                    _PROTOCOL, path, "tool text must precede media and replace structured output"
                )
            texts.append(part.text)
        else:
            reject(_PROTOCOL, path, "unsupported function result content")
    if texts:
        response: dict[str, Any] = {"result": "".join(texts)}
    elif result.structured_content is None:
        response = {}
    else:
        raw = thaw_json(result.structured_content)
        if not isinstance(raw, Mapping):
            response = {"result": raw}
        else:
            response = dict(raw)
    if result.is_error and set(response) != {"error"}:
        response = {"error": response}
    function_response: dict[str, Any] = {"id": result.call_id, "name": name, "response": response}
    if attachments:
        function_response["parts"] = attachments
    payload = {"functionResponse": function_response}
    if result.media_resolution is not None:
        if not attachments:
            reject(_PROTOCOL, f"{parameter}.media_resolution", "mediaResolution requires media")
        payload["mediaResolution"] = _encode_resolution(
            result.media_resolution, parameter=f"{parameter}.media_resolution"
        )
    return payload


def _encode_reasoning_part(
    reasoning: ReasoningSummary,
    *,
    parameter: str,
    model: str,
    encode_opaque_state: OpaqueStateEncodeHook | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"text": reasoning.text, "thought": True}
    if reasoning.opaque_state is not None:
        payload["thoughtSignature"] = _encode_opaque_blob(
            reasoning.opaque_state,
            parameter=parameter,
            model=model,
            encode_opaque_state=encode_opaque_state,
        )
    return payload


def _carried_reasoning_signature(
    reasoning: ReasoningSummary,
    encoded: Mapping[str, Any],
    current: str | None,
) -> str | None:
    """Return the sealed reasoning carrier to repeat on the next functionCall.

    Gemini clients may drop thought parts from history (gemini-cli does) but
    keep a functionCall's signature, which is where Gemini itself puts the
    state of a function-calling step. Native Gemini signatures keep their
    original placement.
    """
    signature = encoded.get("thoughtSignature")
    if isinstance(signature, str) and _is_foreign_state(reasoning.opaque_state):
        return signature
    return current


def _encode_opaque_blob(
    state: OpaqueState,
    *,
    parameter: str,
    model: str,
    encode_opaque_state: OpaqueStateEncodeHook | None,
) -> str:
    if state.origin_protocol is _PROTOCOL and isinstance(state.blob, str):
        if state.origin_model != model:
            reject(_PROTOCOL, parameter, "opaque state model provenance does not match")
        return state.blob
    if encode_opaque_state is None:
        reject(_PROTOCOL, parameter, "foreign opaque state requires capsule encoder context")
    try:
        capsule = encode_opaque_state(
            state,
            protocol=_PROTOCOL,
            model=state.origin_model,
            item_id=state.item_id,
        )
    except ValueError:
        reject(_PROTOCOL, parameter, "opaque state could not be sealed")
    if not isinstance(capsule, str) or not capsule.startswith("rmr1."):
        reject(_PROTOCOL, parameter, "capsule encoder returned invalid state")
    # Gemini declares thoughtSignature as bytes; its JSON form must be standard Base64.
    return base64.b64encode(capsule.encode("utf-8")).decode("ascii")


def _encode_tools(tools: tuple[ToolDefinition, ...]) -> dict[str, Any]:
    declarations = []
    for tool in tools:
        declaration: dict[str, Any] = {
            "name": tool.name,
            "parametersJsonSchema": thaw_json(tool.input_schema),
        }
        if tool.description is not None:
            declaration["description"] = tool.description
        if tool.strict is not None:
            reject(_PROTOCOL, f"tools.{tool.name}.strict", "Gemini tools lack strict mode")
        declarations.append(declaration)
    return {"functionDeclarations": declarations}


def _encode_tool_config(choice: ToolChoice | None) -> dict[str, Any] | None:
    if choice is None:
        return None
    calling: dict[str, Any]
    if choice.mode == "auto":
        calling = {"mode": "AUTO"}
    elif choice.mode == "none":
        calling = {"mode": "NONE"}
    elif choice.mode == "required":
        calling = {"mode": "ANY"}
    elif choice.mode == "function" and choice.name:
        calling = {"mode": "ANY", "allowedFunctionNames": [choice.name]}
    else:
        reject(_PROTOCOL, "tool_choice.mode", f"unsupported mode {choice.mode!r}")
    return {"functionCallingConfig": calling}


def _encode_generation_config(request: SemanticRequest) -> dict[str, Any]:
    config: dict[str, Any] = {}
    fields = (
        ("temperature", "temperature", request.temperature),
        ("topP", "top_p", request.top_p),
        ("topK", "top_k", request.top_k),
        ("maxOutputTokens", "max_output_tokens", request.max_output_tokens),
        ("candidateCount", "candidate_count", request.candidate_count),
        ("responseMimeType", "response_mime_type", request.response_mime_type),
        ("frequencyPenalty", "frequency_penalty", request.frequency_penalty),
        ("presencePenalty", "presence_penalty", request.presence_penalty),
    )
    for wire_name, semantic_name, value in fields:
        if value is not None or f"generationConfig.{wire_name}" in request.explicit_fields:
            config[wire_name] = value
    if request.stop_sequences or "generationConfig.stopSequences" in request.explicit_fields:
        config["stopSequences"] = list(request.stop_sequences)
    if request.structured_output is not None:
        config["responseJsonSchema"] = _gemini_output_schema(request.structured_output)
    if request.reasoning is not None:
        config["thinkingConfig"] = _encode_thinking_config(request.reasoning)
    return config


def _encode_thinking_config(reasoning: ReasoningConfig) -> dict[str, Any]:
    if reasoning.effort in _GEMINI_THINKING_LEVELS:
        if reasoning.enabled is False or reasoning.budget_tokens is not None:
            reject(_PROTOCOL, "reasoning", "thinkingLevel cannot combine with a budget")
        level_config: dict[str, Any] = {"thinkingLevel": reasoning.effort}
        if reasoning.enabled is True:
            level_config["includeThoughts"] = True
        return level_config
    if reasoning.effort not in {None, "adaptive"}:
        reject(_PROTOCOL, "reasoning.effort", "Gemini has no matching thinking level")
    if reasoning.enabled is False:
        if reasoning.budget_tokens is not None:
            reject(_PROTOCOL, "reasoning.budget_tokens", "disabled reasoning has no budget")
        return {"thinkingBudget": 0, "includeThoughts": False}
    config: dict[str, Any] = {}
    if reasoning.effort == "adaptive":
        if reasoning.budget_tokens is not None:
            reject(_PROTOCOL, "reasoning.budget_tokens", "adaptive reasoning has no budget")
        config["thinkingBudget"] = -1
    elif reasoning.budget_tokens is not None:
        config["thinkingBudget"] = reasoning.budget_tokens
    if reasoning.enabled is True:
        config["includeThoughts"] = True
    return config


def _gemini_output_schema(value: Mapping[str, Any]) -> dict[str, Any]:
    raw = thaw_json(value)
    if "format" in raw and isinstance(raw["format"], Mapping):
        raw = dict(raw["format"])
    if raw.get("type") == "json_schema" and isinstance(raw.get("json_schema"), Mapping):
        raw = dict(raw["json_schema"])
    if raw.get("type") == "json_schema" and isinstance(raw.get("schema"), Mapping):
        return dict(raw["schema"])
    if isinstance(raw.get("schema"), Mapping):
        return dict(raw["schema"])
    if raw.get("type") in {"object", "array", "string", "number", "integer", "boolean"}:
        return raw
    reject(_PROTOCOL, "structured_output", "unsupported structured output shape")


def _decode_response(
    payload: Mapping[str, Any],
    *,
    fallback_model: str | None,
    origin_provider: str | None,
    decode_opaque_state: OpaqueStateDecodeHook | None,
) -> SemanticResponse:
    body = require_mapping(payload, protocol=_PROTOCOL, parameter="response")
    reject_unknown_keys(
        body,
        frozenset({"candidates", "usageMetadata", "modelVersion", "promptFeedback"}),
        protocol=_PROTOCOL,
        parameter="response",
    )
    model_value = body.get("modelVersion")
    model = (
        optional_string(model_value, protocol=_PROTOCOL, parameter="response.modelVersion")
        if model_value is not None
        else fallback_model
    )
    if not model:
        decode_reject(
            _PROTOCOL,
            "response.modelVersion",
            "response lacks modelVersion and runtime has no default_model",
        )
    prompt_feedback, prompt_terminal = _decode_prompt_feedback(
        body.get("promptFeedback"),
        parameter="response.promptFeedback",
    )
    candidates_value = body.get("candidates")
    if candidates_value is None and prompt_terminal is not None:
        candidates: list[Any] | tuple[Any, ...] = ()
    else:
        candidates = require_list(
            candidates_value,
            protocol=_PROTOCOL,
            parameter="response.candidates",
        )
    if not candidates and prompt_terminal is not None:
        return SemanticResponse(
            model=model,
            output=(),
            usage=_decode_usage(body.get("usageMetadata")),
            terminal=prompt_terminal,
            metadata={"gemini_prompt_feedback": prompt_feedback or {}},
        )
    if len(candidates) != 1:
        decode_reject(_PROTOCOL, "response.candidates", "exactly one candidate is required")
    if prompt_terminal is not None:
        decode_reject(
            _PROTOCOL,
            "response.promptFeedback",
            "blocked prompt cannot include an output candidate",
        )
    candidate = require_mapping(
        candidates[0], protocol=_PROTOCOL, parameter="response.candidates[0]"
    )
    reject_unknown_keys(
        candidate,
        frozenset({"content", "finishReason", "index"}),
        protocol=_PROTOCOL,
        parameter="response.candidates[0]",
    )
    index = optional_int(
        candidate.get("index", 0),
        protocol=_PROTOCOL,
        parameter="response.candidates[0].index",
    )
    if index != 0:
        decode_reject(_PROTOCOL, "response.candidates[0].index", "must be zero")
    content = require_mapping(
        candidate.get("content"),
        protocol=_PROTOCOL,
        parameter="response.candidates[0].content",
    )
    messages = _decode_content(
        content,
        parameter="response.candidates[0].content",
        content_index=0,
        model=model,
        prior_calls={},
        origin_provider=origin_provider,
        decode_opaque_state=decode_opaque_state,
    )
    if len(messages) != 1 or messages[0].role is not MessageRole.ASSISTANT:
        decode_reject(
            _PROTOCOL,
            "response.candidates[0].content",
            "candidate content must be one model message",
        )
    finish = optional_string(
        candidate.get("finishReason"),
        protocol=_PROTOCOL,
        parameter="response.candidates[0].finishReason",
    )
    semantic_finish = None
    if finish is not None:
        semantic_finish = _FINISH_TO_SEMANTIC.get(finish)
        if semantic_finish is None:
            decode_reject(
                _PROTOCOL,
                "response.candidates[0].finishReason",
                f"unsupported finish reason {finish!r}",
            )
    return SemanticResponse(
        model=model,
        output=messages,
        usage=_decode_usage(body.get("usageMetadata")),
        terminal=TerminalMetadata(
            finish_reason=semantic_finish,
            response_status=(
                "incomplete" if semantic_finish in {"length", "content_filter"} else "completed"
            ),
        ),
        metadata=(
            {"gemini_prompt_feedback": prompt_feedback} if prompt_feedback is not None else {}
        ),
    )


def _decode_prompt_feedback(
    value: object,
    *,
    parameter: str,
) -> tuple[dict[str, Any] | None, TerminalMetadata | None]:
    if value is None:
        return None, None
    feedback = thaw_json(require_mapping(value, protocol=_PROTOCOL, parameter=parameter))
    block_reason_value = feedback.get("blockReason")
    if block_reason_value is None:
        return feedback, None
    require_string(
        block_reason_value,
        protocol=_PROTOCOL,
        parameter=f"{parameter}.blockReason",
        allow_empty=False,
    )
    if "blockReasonMessage" in feedback:
        optional_string(
            feedback.get("blockReasonMessage"),
            protocol=_PROTOCOL,
            parameter=f"{parameter}.blockReasonMessage",
        )
    return feedback, TerminalMetadata(
        finish_reason="content_filter",
        response_status="incomplete",
        incomplete_details={"reason": "content_filter"},
        transport_termination="explicit_terminal",
    )


def _decode_usage(value: object) -> Usage | None:
    if value is None:
        return None
    usage = require_mapping(value, protocol=_PROTOCOL, parameter="response.usageMetadata")
    reject_unknown_keys(
        usage,
        frozenset(
            {
                "promptTokenCount",
                "candidatesTokenCount",
                "totalTokenCount",
                "cachedContentTokenCount",
                "thoughtsTokenCount",
            }
        ),
        protocol=_PROTOCOL,
        parameter="response.usageMetadata",
    )
    return Usage(
        input_tokens=optional_int(
            usage.get("promptTokenCount"),
            protocol=_PROTOCOL,
            parameter="response.usageMetadata.promptTokenCount",
        ),
        output_tokens=optional_int(
            usage.get("candidatesTokenCount"),
            protocol=_PROTOCOL,
            parameter="response.usageMetadata.candidatesTokenCount",
        ),
        total_tokens=optional_int(
            usage.get("totalTokenCount"),
            protocol=_PROTOCOL,
            parameter="response.usageMetadata.totalTokenCount",
        ),
        cached_input_tokens=optional_int(
            usage.get("cachedContentTokenCount"),
            protocol=_PROTOCOL,
            parameter="response.usageMetadata.cachedContentTokenCount",
        ),
        reasoning_tokens=optional_int(
            usage.get("thoughtsTokenCount"),
            protocol=_PROTOCOL,
            parameter="response.usageMetadata.thoughtsTokenCount",
        ),
    )


def _encode_response(
    response: SemanticResponse,
    *,
    encode_opaque_state: OpaqueStateEncodeHook | None,
) -> dict[str, Any]:
    parts = []
    carried_signature: str | None = None
    for item_index, item in enumerate(response.output):
        content = item.content if isinstance(item, SemanticMessage) else (item,)
        if isinstance(item, SemanticMessage) and item.role is not MessageRole.ASSISTANT:
            reject(_PROTOCOL, f"response.output[{item_index}].role", "must be assistant")
        for part_index, part in enumerate(content):
            path = f"response.output[{item_index}].content[{part_index}]"
            if isinstance(part, TextContent):
                parts.append({"text": part.text})
            elif isinstance(part, ImageContent | FileContent):
                parts.append(_encode_data_part(part, parameter=path))
            elif isinstance(part, ToolCall):
                function_call = _encode_function_call(
                    part,
                    parameter=path,
                    model=response.model,
                    encode_opaque_state=encode_opaque_state,
                )
                if carried_signature is not None and "thoughtSignature" not in function_call:
                    function_call["thoughtSignature"] = carried_signature
                    carried_signature = None
                parts.append(function_call)
            elif isinstance(part, ReasoningSummary):
                reasoning = _encode_reasoning_part(
                    part,
                    parameter=path,
                    model=response.model,
                    encode_opaque_state=encode_opaque_state,
                )
                carried_signature = _carried_reasoning_signature(part, reasoning, carried_signature)
                parts.append(reasoning)
            elif isinstance(part, RefusalContent):
                reject(_PROTOCOL, path, "Gemini has no distinct refusal content block")
            else:
                reject(_PROTOCOL, path, f"unsupported response output {type(part).__name__}")

    finish = None
    if response.terminal is not None:
        terminal = response.terminal
        if terminal.stop_sequence is not None:
            reject(_PROTOCOL, "response.terminal.stop_sequence", "Gemini lacks stop sequence")
        if terminal.error_code is not None or terminal.error_message is not None:
            reject(_PROTOCOL, "response.terminal", "Gemini candidate cannot carry an error")
        status_error = _terminal_status_error(terminal)
        if status_error is not None:
            reject(
                _PROTOCOL,
                "response.terminal.response_status",
                f"Gemini candidates cannot represent {terminal.response_status!r} status",
            )
        if terminal.transport_status is not None:
            reject(
                _PROTOCOL,
                "response.terminal.transport_status",
                "transport status is not a candidate field",
            )
        if terminal.finish_reason is not None:
            finish = _FINISH_FROM_SEMANTIC.get(terminal.finish_reason)
            if finish is None:
                reject(
                    _PROTOCOL,
                    "response.terminal.finish_reason",
                    f"unsupported reason {terminal.finish_reason!r}",
                )
    if finish is None:
        finish = "STOP"
    candidate: dict[str, Any] = {
        "content": {"role": "model", "parts": parts},
        "finishReason": finish,
        "index": 0,
    }
    payload: dict[str, Any] = {
        "candidates": [candidate],
        "modelVersion": response.model,
    }
    usage = _encode_usage(response.usage)
    if usage is not None:
        payload["usageMetadata"] = usage
    projectable_metadata = {"created", "created_at", "object"}
    unknown_metadata = sorted(set(response.metadata) - projectable_metadata)
    if unknown_metadata:
        key = unknown_metadata[0]
        reject(_PROTOCOL, f"response.metadata.{key}", "metadata is not portable")
    created = response.metadata.get("created")
    created_at = response.metadata.get("created_at")
    if created is not None and (not isinstance(created, int) or isinstance(created, bool)):
        reject(_PROTOCOL, "response.metadata.created", "must be an integer")
    if created_at is not None and (
        not isinstance(created_at, int | float) or isinstance(created_at, bool)
    ):
        reject(_PROTOCOL, "response.metadata.created_at", "must be a number")
    if created is not None and created_at is not None and created != created_at:
        reject(_PROTOCOL, "response.metadata.created_at", "conflicts with created")
    source_object = response.metadata.get("object")
    if source_object is not None and source_object not in {"chat.completion", "response"}:
        reject(_PROTOCOL, "response.metadata.object", "metadata is not portable")
    return payload


def _encode_usage(usage: Usage | None) -> dict[str, Any] | None:
    if usage is None:
        return None
    if usage.mode is not UsageMode.SNAPSHOT:
        reject(_PROTOCOL, "response.usage.mode", "non-stream usage must be a snapshot")
    payload = {}
    for name, value in (
        ("promptTokenCount", usage.input_tokens),
        ("candidatesTokenCount", usage.output_tokens),
        ("totalTokenCount", usage.total_tokens),
        ("cachedContentTokenCount", usage.cached_input_tokens),
        ("thoughtsTokenCount", usage.reasoning_tokens),
    ):
        if value is not None:
            payload[name] = value
    return payload


__all__ = ["GeminiRuntime", "GeminiStreamDecoder", "GeminiStreamEncoder"]
