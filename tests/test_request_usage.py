"""Request accounting is independent of full audit and downstream usage projection."""

from unittest.mock import patch

import pytest

from router_maestro.protocols import TerminalMetadata, Usage
from router_maestro.providers.base import ResponseStatus, TerminalOutcome, TransportTermination
from router_maestro.routing.model_ref import ModelRef
from router_maestro.runtime.request_usage import RequestUsage, client_label


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"user-agent": "DeepSeekHarness/0.3.0"}, "dsh"),
        ({"user-agent": "Hermes-Agent/1.0"}, "hermes"),
        ({"originator": "codex_cli_rs"}, "codex"),
        ({"user-agent": "OpenClaw/2026.11"}, "openclaw"),
        ({"x-router-maestro-client": "Hermes", "user-agent": "codex/1"}, "hermes"),
        ({"user-agent": "OpenAI/Python", "x-router-maestro-client": "private"}, "unknown"),
        ({"user-agent": "not-codex/1.0", "authorization": "Bearer test"}, "unknown"),
    ],
)
def test_client_hint_is_allowlisted(headers, expected):
    assert client_label(headers) == expected


def _line(usage: RequestUsage) -> str:
    success = TerminalOutcome(TransportTermination.EXPLICIT_TERMINAL, ResponseStatus.COMPLETED)
    with (
        patch("router_maestro.runtime.request_usage.time.perf_counter", return_value=12.0),
        patch("router_maestro.runtime.request_usage.logger.info") as info,
    ):
        usage.log("req-1", "unknown", 200, success)
    info.assert_called_once()
    fmt, *args = info.call_args.args
    return fmt % tuple(args)


def test_responses_stream_uses_final_route_and_nested_cumulative_usage():
    usage = RequestUsage("openai_responses", True, started=10.0)
    usage.attempt(ModelRef("github-copilot", "gpt-6-sol"), "openai_chat")
    usage.attempt(ModelRef("deepseek", "deepseek-flash"), "openai_responses")
    usage.observe_wire({"type": "response.created", "response": {"usage": None}})
    usage.observe_wire({"type": "response.output_text.delta", "delta": "private"})
    usage.observe_wire(
        {"type": "response.in_progress", "response": {"usage": {"output_tokens": 3}}}
    )
    usage.observe_wire(
        {
            "type": "response.completed",
            "response": {
                "model": "do-not-log-raw-model",
                "output": ["private"],
                "usage": {
                    "input_tokens": 1000,
                    "input_tokens_details": {"cached_tokens": 900},
                    "output_tokens": 800,
                    "output_tokens_details": {"reasoning_tokens": 200},
                    "total_tokens": 1800,
                },
            },
        }
    )
    line = _line(usage)
    assert "provider=deepseek model=deepseek-flash upstream=openai_responses attempts=2" in line
    assert "input_tokens=1000 cached_tokens=900" in line
    assert "output_tokens=800 reasoning_tokens=200 total_tokens=1800" in line
    assert "elapsed_ms=2000.0 e2e_tps=400.00" in line
    assert all(value not in line for value in ("private", "copilot", "do-not-log"))


def test_chat_usage_tail_and_deepseek_cache_extension():
    usage = RequestUsage("openai_chat", True, upstream="openai_chat")
    usage.observe_wire({"choices": [{"finish_reason": "stop"}]})
    usage.observe_wire(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 34,
                "prompt_cache_hit_tokens": 32,
                "prompt_cache_miss_tokens": 2,
                "completion_tokens": 6,
                "total_tokens": 40,
            },
        }
    )
    assert (usage.input_tokens, usage.cached_tokens, usage.output_tokens) == (34, 32, 6)


def test_anthropic_message_start_and_delta_are_partial_snapshots():
    usage = RequestUsage("anthropic_messages", True, upstream="anthropic_messages")
    usage.observe_wire(
        {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 8,
                    "cache_read_input_tokens": 600,
                    "cache_creation_input_tokens": 12,
                    "output_tokens": 1,
                }
            },
        }
    )
    usage.observe_wire({"type": "message_delta", "usage": {"output_tokens": 18}})
    usage.observe_wire({"type": "message_stop"})
    assert (usage.input_tokens, usage.cached_tokens, usage.cache_write_tokens) == (8, 600, 12)
    assert usage.output_tokens == 18
    assert usage.total_tokens is None


def test_gemini_partial_usage_preserves_zero_and_latest_counts():
    usage = RequestUsage("gemini", True, upstream="gemini")
    usage.observe_wire({"usageMetadata": {"promptTokenCount": 20, "cachedContentTokenCount": 0}})
    usage.observe_wire({"usageMetadata": {"candidatesTokenCount": 8, "thoughtsTokenCount": 4}})
    assert (
        usage.input_tokens,
        usage.cached_tokens,
        usage.output_tokens,
        usage.reasoning_tokens,
    ) == (20, 0, 8, 4)


def test_malformed_counters_and_error_payload_are_never_logged():
    usage = RequestUsage("openai_responses", False)
    usage.attempt(ModelRef("private\nforged", "sk-private"), "openai_responses")
    usage.observe_wire(
        {
            "status": "failed",
            "error": {"message": "private details"},
            "usage": {
                "input_tokens": True,
                "output_tokens": -2,
                "total_tokens": "private",
                "input_tokens_details": ["private"],
                "output_tokens_details": {"reasoning_tokens": 2**128},
            },
        }
    )
    line = _line(usage)
    assert "private" not in line and "\n" not in line
    assert "provider=unknown model=unknown" in line
    assert "status=200 result=failed input_tokens=-" in line
    assert "output_tokens=- reasoning_tokens=- total_tokens=-" in line


def test_semantic_messages_usage_preserves_separate_cache_and_missing_total():
    usage = RequestUsage("openai_chat", False, upstream="anthropic_messages")
    usage.observe_semantic(
        Usage(input_tokens=3, cached_input_tokens=5, output_tokens=7, total_tokens=10),
        TerminalMetadata(response_status="incomplete"),
        {"cache_creation_input_tokens": 12},
    )
    assert usage.result == "incomplete"
    assert usage.cache_write_tokens == 12
    assert usage.total_tokens is None
