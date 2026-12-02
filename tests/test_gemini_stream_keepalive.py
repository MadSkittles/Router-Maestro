"""Tests for the Gemini-route SSE keepalive frame.

The official Gemini SDKs do not accept SSE comments. The Go SDK, used by
Antigravity, fails with ``iterateResponseStream: invalid stream chunk:
: keepalive`` on any non-empty block that does not start with ``data``. The
Python SDK passes such a line to ``json.loads``. All of them skip empty
blocks, so the Gemini route keeps idle streams alive with blank lines.
"""

import asyncio
import re
from collections.abc import AsyncGenerator
from unittest.mock import patch

import pytest

from router_maestro.server.routes.gemini import GEMINI_KEEPALIVE_FRAME
from router_maestro.server.streaming import SSE_KEEPALIVE_COMMENT, resilient_sse_generator

_DATA_FRAME = 'data: {"candidates": []}\r\n\r\n'


def _go_sdk_chunks(wire: str) -> list[str]:
    """Split like go-genai: one chunk per blank-line-delimited block, empty ones skipped."""
    chunks = []
    for block in re.split(r"\r\n\r\n|\n\n", wire):
        block = block.removesuffix("\r")
        if not block:
            continue
        prefix, _, _ = block.partition(":")
        if prefix != "data":
            raise AssertionError(f"iterateResponseStream: invalid stream chunk: {block}")
        chunks.append(block)
    return chunks


def _python_sdk_lines(wire: str) -> list[str]:
    """Read like google-genai: non-empty lines must carry a ``data: `` payload."""
    lines = [line for line in re.split(r"\r\n|\r|\n", wire) if line]
    for line in lines:
        assert line.startswith("data: "), f"google-genai would json.loads {line!r}"
    return lines


async def _slow_then_done(delay: float, item: str) -> AsyncGenerator[str]:
    await asyncio.sleep(delay)
    yield item


def test_gemini_keepalive_frame_is_skipped_by_gemini_sdk_parsers() -> None:
    wire = _DATA_FRAME + GEMINI_KEEPALIVE_FRAME + GEMINI_KEEPALIVE_FRAME + _DATA_FRAME

    assert GEMINI_KEEPALIVE_FRAME.strip() == ""
    assert _go_sdk_chunks(wire) == ['data: {"candidates": []}'] * 2
    assert len(_python_sdk_lines(wire)) == 2
    assert _go_sdk_chunks(GEMINI_KEEPALIVE_FRAME + _DATA_FRAME) == ['data: {"candidates": []}']


def test_sse_comment_keepalive_breaks_the_go_sdk() -> None:
    with pytest.raises(AssertionError, match="invalid stream chunk: : keepalive"):
        _go_sdk_chunks(_DATA_FRAME + SSE_KEEPALIVE_COMMENT + _DATA_FRAME)


@pytest.mark.asyncio
async def test_idle_gemini_stream_emits_only_parseable_keepalives() -> None:
    with patch("router_maestro.server.streaming.SSE_KEEPALIVE_INTERVAL", 0.05):
        frames = [
            frame
            async for frame in resilient_sse_generator(
                _slow_then_done(0.2, _DATA_FRAME),
                keepalive_frame=GEMINI_KEEPALIVE_FRAME,
            )
        ]

    assert GEMINI_KEEPALIVE_FRAME in frames
    assert _go_sdk_chunks("".join(frames)) == ['data: {"candidates": []}']


def test_gemini_stream_route_passes_blank_keepalive() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from router_maestro.server.routes import gemini as gemini_route

    captured: dict[str, str] = {}
    original = gemini_route.sse_streaming_response

    def _spy(generator, keepalive_frame=SSE_KEEPALIVE_COMMENT):
        captured["keepalive_frame"] = keepalive_frame
        return original(generator, keepalive_frame=keepalive_frame)

    app = FastAPI()
    app.include_router(gemini_route.router)

    with patch.object(gemini_route, "sse_streaming_response", side_effect=_spy):
        response = TestClient(app).post(
            "/api/gemini/v1beta/models/test:streamGenerateContent?alt=sse",
            json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )

    assert response.status_code == 200
    assert captured.get("keepalive_frame") == GEMINI_KEEPALIVE_FRAME
    _go_sdk_chunks(response.text)
