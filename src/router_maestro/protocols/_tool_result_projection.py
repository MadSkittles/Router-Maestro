"""Project tool outputs onto protocols with different media and error support."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import cast, overload

from router_maestro.protocols._wire import reject, thaw_json
from router_maestro.protocols.models import (
    ContentBlock,
    FileContent,
    ImageContent,
    MessageRole,
    SemanticItem,
    SemanticMessage,
    TextContent,
    ToolResult,
    WireProtocol,
)

_MARKER_KEY = "$router_maestro"
_MARKER_TYPE = "tool_result"
_VERSION = 1
_PROJECTION_KEYS = frozenset({_MARKER_KEY, "is_error", "output"})
_MARKER_KEYS = frozenset({"type", "version"})


class ToolResultProjectionError(ValueError):
    """A reserved tool-result projection uses an unsupported version."""


def tool_result_blocks(
    result: ToolResult, *, protocol: WireProtocol, parameter: str
) -> tuple[ContentBlock, ...]:
    """Keep Gemini's response object alongside the ordered media it references."""
    if result.structured_content is None:
        return result.content
    text = json.dumps(thaw_json(result.structured_content), ensure_ascii=False)
    blocks: list[ContentBlock] = [TextContent(text)]
    for index, part in enumerate(result.content):
        if not isinstance(part, ImageContent | FileContent):
            reject(protocol, f"{parameter}.content[{index}]", "expected a media attachment")
        if isinstance(part, ImageContent):
            if part.filename is not None:
                # Image blocks have no filename field for a structured $ref.
                blocks.append(
                    TextContent(json.dumps({"displayName": part.filename}, ensure_ascii=False))
                )
            if part.detail is None and result.media_resolution is not None:
                part = replace(part, detail=result.media_resolution)
        blocks.append(part)
    return tuple(blocks)


def iter_chat_input(items: tuple[SemanticItem, ...]) -> Iterator[tuple[int, SemanticItem]]:
    """Chat needs every tool message before the follow-up images of a parallel call."""
    pending: list[tuple[int, str, tuple[ContentBlock, ...]]] = []

    def image_message() -> tuple[int, SemanticMessage]:
        blocks: list[ContentBlock] = []
        for _, call_id, media in pending:
            if len(pending) > 1:
                blocks.append(
                    TextContent(json.dumps({"tool_call_id": call_id}, ensure_ascii=False))
                )
            blocks.extend(media)
        return pending[0][0], SemanticMessage(role=MessageRole.USER, content=tuple(blocks))

    for index, item in enumerate(items):
        if isinstance(item, ToolResult):
            item = SemanticMessage(role=MessageRole.TOOL, content=(item,))
        if not isinstance(item, SemanticMessage) or item.role is not MessageRole.TOOL:
            if pending:
                yield image_message()
                pending.clear()
        elif len(item.content) == 1 and isinstance(item.content[0], ToolResult):
            result = item.content[0]
            if result.structured_content is not None and result.content:
                blocks = tool_result_blocks(
                    result, protocol=WireProtocol.OPENAI_CHAT, parameter=f"input[{index}]"
                )
                pending.append((index, result.call_id, blocks[1:]))
                text_result = replace(
                    result, content=blocks[:1], structured_content=None, media_resolution=None
                )
                item = replace(item, content=(text_result,))
        yield index, item
    if pending:
        yield image_message()


@overload
def project_tool_result_output(output: str, *, is_error: bool) -> str: ...


@overload
def project_tool_result_output(output: object, *, is_error: bool) -> object: ...


def project_tool_result_output(output: object, *, is_error: bool) -> object:
    """Encode error state, escaping literal values that collide with the reserved envelope."""
    if not is_error and _projection_candidate(output) is None:
        return output
    return json.dumps(
        {
            _MARKER_KEY: {"type": _MARKER_TYPE, "version": _VERSION},
            "is_error": is_error,
            "output": output,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def unproject_tool_result_output(output: object) -> tuple[object, bool]:
    """Decode at most one projection layer and return the original output plus error state."""
    projection = _projection_candidate(output)
    if projection is None:
        return output, False
    marker = cast(Mapping[str, object], projection[_MARKER_KEY])
    version = marker["version"]
    if not isinstance(version, int) or isinstance(version, bool) or version != _VERSION:
        raise ToolResultProjectionError(f"unsupported tool-result projection version {version!r}")
    return projection["output"], cast(bool, projection["is_error"])


def _projection_candidate(output: object) -> Mapping[str, object] | None:
    if not isinstance(output, str):
        return None
    try:
        decoded = cast(object, json.loads(output))
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, Mapping) or set(decoded) != _PROJECTION_KEYS:
        return None
    marker = decoded.get(_MARKER_KEY)
    if (
        not isinstance(marker, Mapping)
        or set(marker) != _MARKER_KEYS
        or marker.get("type") != _MARKER_TYPE
        or not isinstance(decoded.get("is_error"), bool)
    ):
        return None
    return cast(Mapping[str, object], decoded)


__all__ = [
    "ToolResultProjectionError",
    "iter_chat_input",
    "project_tool_result_output",
    "tool_result_blocks",
    "unproject_tool_result_output",
]
