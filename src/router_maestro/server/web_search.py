"""Shared policy and bounded result handling for native web search tools."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

from router_maestro.config.priorities import WEB_SEARCH_DISABLED
from router_maestro.providers.base import ProviderError, ProviderFailureKind, RequestOptionError
from router_maestro.providers.web_search import (
    SearchResult,
    WebFetchProvider,
    WebQuery,
    WebSearchProvider,
)
from router_maestro.routing.router import Router
from router_maestro.utils import get_logger

logger = get_logger("server.web_search")


def search_provider(router: Router) -> WebSearchProvider:
    backend = router._get_priorities_config().web_search
    if backend == WEB_SEARCH_DISABLED:
        raise ProviderError(
            "Native web search is disabled on this server",
            status_code=503,
            kind=ProviderFailureKind.UNSUPPORTED_OPERATION,
        )
    provider = router.provider_registry.search_provider(router.providers, backend)
    if provider is None:
        raise ProviderError(
            "Web search provider is unavailable or not authenticated",
            status_code=503,
            kind=ProviderFailureKind.AUTHENTICATION,
        )
    return provider


def fetch_provider(provider: WebSearchProvider) -> WebFetchProvider:
    if not isinstance(provider, WebFetchProvider):
        raise ProviderError(
            "The selected search provider does not support page retrieval",
            status_code=503,
            kind=ProviderFailureKind.UNSUPPORTED_OPERATION,
        )
    return provider


def _hostname(value: str) -> str:
    host = value.removesuffix(".").encode("idna").decode("ascii").lower()
    if not host or len(host) > 253:
        raise ValueError
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        labels = host.split(".")
        tld = labels[-1]
        if (
            len(labels) < 2
            or host.endswith((".localhost", ".local", ".internal"))
            or re.fullmatch(r"(?:[a-z]{2,}|xn--[a-z0-9-]{1,59})", tld) is None
            or any(
                not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels
            )
        ):
            raise ValueError from None
    else:
        if not address.is_global or address.is_multicast:
            raise ValueError
    return host


def domains(values: list[str] | None) -> tuple[str, ...]:
    try:
        return tuple(dict.fromkeys(_hostname(value) for value in values or ()))
    except ValueError:
        raise RequestOptionError("Invalid search domain", parameter="domains") from None


def matches_domain(host: str, names: tuple[str, ...]) -> bool:
    return any(host == name or host.endswith("." + name) for name in names)


def allowed_url(url: str, *, allowed: tuple[str, ...] = (), blocked: tuple[str, ...] = ()) -> bool:
    """Apply local URL and domain checks before delegating to a provider."""
    if len(url) > 8192 or "\\" in url or any(c.isspace() or not c.isprintable() for c in url):
        return False
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in ("https", "http") or parsed.username is not None:
            return False
        if not parsed.hostname or parsed.port == 0 or "%" in parsed.hostname:
            return False
        host = _hostname(parsed.hostname)
    except ValueError:
        return False
    return (not allowed or matches_domain(host, allowed)) and not matches_domain(host, blocked)


def usable_results(
    results: Iterable[SearchResult], *, allowed: tuple[str, ...] = (), blocked: tuple[str, ...] = ()
) -> list[SearchResult]:
    seen: set[str] = set()
    output = []
    for result in results:
        if result.url in seen or not allowed_url(result.url, allowed=allowed, blocked=blocked):
            continue
        if not result.excerpt:
            continue
        seen.add(result.url)
        output.append(result)
    return output


def google_search_query(payload: Mapping[str, object]) -> str | None:
    """Recognize only the dedicated, single-question request made by search_web."""
    tools = payload.get("tools")
    if not isinstance(tools, list) or not any(
        isinstance(tool, dict) and "googleSearch" in tool for tool in tools
    ):
        return None
    if tools != [{"googleSearch": {}}]:
        raise RequestOptionError(
            "Web search requires a standalone googleSearch tool without options", parameter="tools"
        )
    extras = set(payload) - {"contents", "tools", "generationConfig", "systemInstruction"}
    if extras or payload.get("generationConfig") not in (None, {}):
        raise RequestOptionError(
            "Unsupported options for a standalone web search", parameter="generationConfig"
        )
    instruction = payload.get("systemInstruction")
    if instruction is not None and (
        not isinstance(instruction, dict)
        or set(instruction) - {"role", "parts"}
        or not isinstance(instruction.get("parts"), list)
        or any(
            not isinstance(part, dict) or set(part) != {"text"} or not isinstance(part["text"], str)
            for part in instruction["parts"]
        )
    ):
        raise RequestOptionError(
            "Expected a text-only search instruction", parameter="systemInstruction"
        )
    contents = payload.get("contents")
    if (
        not isinstance(contents, list)
        or len(contents) != 1
        or not isinstance(contents[0], dict)
        or set(contents[0]) - {"role", "parts"}
        or contents[0].get("role", "user") != "user"
    ):
        raise RequestOptionError("Expected one user search query", parameter="contents")
    parts = contents[0].get("parts")
    if (
        not isinstance(parts, list)
        or len(parts) != 1
        or not isinstance(parts[0], dict)
        or set(parts[0]) != {"text"}
        or not isinstance(parts[0]["text"], str)
        or not parts[0]["text"].strip()
        or len(parts[0]["text"]) > 10000
    ):
        raise RequestOptionError("Expected one plain-text search query", parameter="contents")
    return parts[0]["text"]


async def gemini_search(router: Router, query: str) -> dict[str, Any]:
    """Give Antigravity the actual excerpts and native Gemini source references."""
    provider = search_provider(router)
    hits = usable_results(await provider.search_web(WebQuery(query, count=5)))[:5]
    chunks = []
    supports = []
    excerpts = []
    offset = 0
    for i, hit in enumerate(hits):
        text = hit.excerpt[:1600]
        chunks.append({"web": {"uri": hit.url, "title": hit.title[:300] or hit.url}})
        # The Go client inserts citations at byte offsets, including for CJK.
        end = offset + len(text.encode("utf-8"))
        supports.append(
            {
                "segment": {"partIndex": 0, "startIndex": offset, "endIndex": end, "text": text},
                "groundingChunkIndices": [i],
            }
        )
        excerpts.append(text)
        offset = end + 2
    logger.info("Web search completed client=gemini results=%d", len(hits))
    return {
        "candidates": [
            {
                "index": 0,
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [{"text": "\n\n".join(excerpts) or "No search results found."}],
                },
                "groundingMetadata": {
                    "webSearchQueries": [query],
                    "groundingChunks": chunks,
                    "groundingSupports": supports,
                },
            }
        ]
    }
