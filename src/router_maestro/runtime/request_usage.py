"""Bounded, content-free accounting for one generation request."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from router_maestro.protocols import TerminalMetadata, Usage, WireProtocol
from router_maestro.utils.logging import get_logger

if TYPE_CHECKING:
    from router_maestro.providers.base import TerminalOutcome
    from router_maestro.routing.model_ref import ModelRef

logger = get_logger("usage")

_SAFE_ID = re.compile(r"[a-zA-Z0-9_./:+@\[\]-]{1,192}")
_CLIENTS = {
    "dsh": ("deepseekharness", "deepseek-harness", "dsh-tui", "dsh"),
    "hermes": ("hermes-agent", "hermes"),
    "codex": ("codex_cli_rs", "codex_vscode", "codex_desktop", "codex"),
    "openclaw": ("openclaw",),
    "claude-code": ("claude-cli", "claude-code"),
}


def client_label(headers: Mapping[str, str]) -> str:
    """Classify hints, never persist a raw header or treat it as authenticated."""
    explicit = headers.get("x-router-maestro-client", "").lower()
    if explicit in _CLIENTS:
        return explicit
    if "x-deepseek-harness-session-id" in headers or "x-deepseek-harness-user-id" in headers:
        return "dsh"
    for name in ("originator", "user-agent"):
        product = headers.get(name, "")[:128].lower().partition("/")[0].partition(" ")[0]
        for label, products in _CLIENTS.items():
            if product in products:
                return label
    return "unknown"


def _safe_id(value: str) -> str:
    if not _SAFE_ID.fullmatch(value) or any(
        part.lower().startswith("sk-") for part in value.split("/")
    ):
        return "unknown"
    return value


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _count(value: object, previous: int | None = None) -> int | None:
    # Ignore invalid extensions on the raw pass-through path, including bool and huge ints.
    return value if type(value) is int and 0 <= value < 2**63 else previous


@dataclass(slots=True)
class RequestUsage:
    """Only retain routing facts and cumulative counters, never a response or frame."""

    protocol: str
    stream: bool
    started: float = field(default_factory=time.perf_counter)
    provider: str = "unknown"
    model: str = "unknown"
    upstream: str = "unknown"
    attempts: int = 0
    input_tokens: int | None = None
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    result: str | None = None

    def attempt(self, model: ModelRef, upstream: str) -> None:
        # Only the committed response is observed. Until then track the last attempted route.
        self.attempts += 1
        self.provider = _safe_id(model.provider)
        self.model = _safe_id(model.upstream_id)
        self.upstream = upstream

    def observe_semantic(
        self, usage: Usage | None, terminal: TerminalMetadata | None, metadata: Mapping[str, Any]
    ) -> None:
        if usage is not None:
            self.input_tokens = _count(usage.input_tokens, self.input_tokens)
            self.cached_tokens = _count(usage.cached_input_tokens, self.cached_tokens)
            self.output_tokens = _count(usage.output_tokens, self.output_tokens)
            self.reasoning_tokens = _count(usage.reasoning_tokens, self.reasoning_tokens)
            # Messages synthesizes a partial total in IR; it is not an upstream counter.
            if self.upstream == WireProtocol.ANTHROPIC_MESSAGES:
                self.cache_write_tokens = _count(
                    metadata.get("cache_creation_input_tokens"), self.cache_write_tokens
                )
            else:
                self.total_tokens = _count(usage.total_tokens, self.total_tokens)
        if terminal is not None:
            self._status(terminal.response_status)

    def _status(self, status: object) -> None:
        if isinstance(status, str) and status in ("failed", "cancelled", "incomplete", "unknown"):
            self.result = status

    def observe_wire(self, frame: Mapping[str, Any]) -> None:
        """Read raw identity snapshots without decoding, copying or modifying the wire data."""
        kind = frame.get("type")
        if kind == "error" or frame.get("error") is not None:
            self.result = "failed"
        if self.upstream == WireProtocol.OPENAI_RESPONSES:
            if self.stream:
                response = frame.get("response")
                if not isinstance(response, Mapping):
                    return
                frame = response
            self._status(frame.get("status"))
            if kind in ("response.failed", "response.cancelled", "response.incomplete"):
                self.result = kind.split(".")[1]
        elif self.upstream == WireProtocol.ANTHROPIC_MESSAGES:
            if kind == "message_start":
                frame = _mapping(frame.get("message"))
            if (
                frame.get("stop_reason", _mapping(frame.get("delta")).get("stop_reason"))
                == "max_tokens"
            ):
                self.result = "incomplete"
        elif self.upstream == WireProtocol.OPENAI_CHAT:
            choices = frame.get("choices")
            if (
                isinstance(choices, list)
                and choices
                and _mapping(choices[0]).get("finish_reason") in ("length", "content_filter")
            ):
                self.result = "incomplete"

        if self.upstream == WireProtocol.GEMINI:
            candidates = frame.get("candidates")
            if isinstance(candidates, list) and candidates:
                reason = _mapping(candidates[0]).get("finishReason")
                if reason and reason != "STOP":
                    self.result = "incomplete"
            if _mapping(frame.get("promptFeedback")).get("blockReason"):
                self.result = "incomplete"
            usage = frame.get("usageMetadata")
            if not isinstance(usage, Mapping):
                return
            self.input_tokens = _count(usage.get("promptTokenCount"), self.input_tokens)
            self.cached_tokens = _count(usage.get("cachedContentTokenCount"), self.cached_tokens)
            self.output_tokens = _count(usage.get("candidatesTokenCount"), self.output_tokens)
            self.reasoning_tokens = _count(usage.get("thoughtsTokenCount"), self.reasoning_tokens)
            self.total_tokens = _count(usage.get("totalTokenCount"), self.total_tokens)
            return

        usage = frame.get("usage")
        if not isinstance(usage, Mapping):
            return
        chat = self.upstream == WireProtocol.OPENAI_CHAT
        input_key = "prompt_tokens" if chat else "input_tokens"
        output_key = "completion_tokens" if chat else "output_tokens"
        inputs = _mapping(usage.get(f"{input_key}_details"))
        outputs = _mapping(usage.get(f"{output_key}_details"))
        self.input_tokens = _count(usage.get(input_key), self.input_tokens)
        self.output_tokens = _count(usage.get(output_key), self.output_tokens)
        self.total_tokens = _count(usage.get("total_tokens"), self.total_tokens)
        self.cached_tokens = _count(
            inputs.get(
                "cached_tokens",
                usage.get("prompt_cache_hit_tokens", usage.get("cache_read_input_tokens")),
            ),
            self.cached_tokens,
        )
        self.cache_write_tokens = _count(
            inputs.get("cache_write_tokens", usage.get("cache_creation_input_tokens")),
            self.cache_write_tokens,
        )
        self.reasoning_tokens = _count(
            outputs.get("reasoning_tokens", usage.get("reasoning_tokens")), self.reasoning_tokens
        )

    def log(
        self, request_id: str, client: str, status: int | None, outcome: TerminalOutcome
    ) -> None:
        elapsed = time.perf_counter() - self.started
        result = self.result if outcome.is_success and self.result else outcome.response_status
        if outcome.transport == "unexpected_eof":
            result = "unexpected_eof"
        tps = None
        if elapsed > 0 and self.output_tokens is not None and result in ("completed", "incomplete"):
            tps = f"{self.output_tokens / elapsed:.2f}"
        logger.info(
            "Request usage: request_id=%s client=%s protocol=%s stream=%s provider=%s model=%s "
            "upstream=%s attempts=%d status=%s result=%s input_tokens=%s cached_tokens=%s "
            "cache_write_tokens=%s output_tokens=%s reasoning_tokens=%s total_tokens=%s "
            "elapsed_ms=%.1f e2e_tps=%s",
            request_id,
            client,
            self.protocol,
            int(self.stream),
            self.provider,
            self.model,
            self.upstream,
            self.attempts,
            status or "-",
            result,
            *(
                value if value is not None else "-"
                for value in (
                    self.input_tokens,
                    self.cached_tokens,
                    self.cache_write_tokens,
                    self.output_tokens,
                    self.reasoning_tokens,
                    self.total_tokens,
                )
            ),
            elapsed * 1000,
            tps or "-",
        )
