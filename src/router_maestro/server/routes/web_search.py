"""Authenticated standalone search and page retrieval for Codex and DSH."""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from itertools import count
from secrets import randbits

from fastapi import APIRouter, Depends, Request

from router_maestro.providers.base import RequestOptionError
from router_maestro.providers.web_search import SearchResults, WebPage, WebQuery, WebQueryValidator
from router_maestro.routing.router import Router
from router_maestro.server.dependencies import get_app_router
from router_maestro.server.schemas.web_search import (
    AlphaSearchRequest,
    AlphaSearchResponse,
    FindInPage,
    OpenPage,
    SearchQuery,
    TextResult,
    WebFetchRequest,
    WebSearchRequest,
)
from router_maestro.server.web_search import (
    allowed_url,
    domains,
    fetch_provider,
    matches_domain,
    search_provider,
    usable_results,
)
from router_maestro.utils import get_logger

router = APIRouter()
logger = get_logger("server.alpha_search")


@router.post("/v1/tools/search")
@router.post("/api/anthropic/v1/tools/search")
async def search_web(
    body: WebSearchRequest, model_router: Router = Depends(get_app_router)
) -> SearchResults:
    """DSH Auto constructs the unprefixed path from the API key deployment origin."""
    if body.need_content:
        raise RequestOptionError("Use Fetch for full page content", parameter="need_content")
    provider = search_provider(model_router)
    # DSH can include part of the user's prompt as ori_question. Only forward the query.
    hits = await provider.search_web(WebQuery(body.query, count=body.count))
    return SearchResults(results=usable_results(hits)[: body.count])


@router.post("/v1/tools/fetch")
@router.post("/api/anthropic/v1/tools/fetch")
async def fetch_page(
    body: WebFetchRequest, model_router: Router = Depends(get_app_router)
) -> WebPage:
    """Delegate a public page read to the configured backend."""
    if not allowed_url(body.url):
        raise RequestOptionError("Invalid or disallowed web URL", parameter="url")
    return await fetch_provider(search_provider(model_router)).fetch_page(body.url)


class SearchReferences:
    """Short-lived app-local references. Store URLs only, never questions or page bodies."""

    def __init__(self) -> None:
        self._refs: OrderedDict[tuple[str, str, str], tuple[float, str]] = OrderedDict()
        # Prevent an old reference from resolving to unrelated content after a restart.
        self._turns = count(randbits(48))

    def next_turn(self) -> int:
        return next(self._turns)

    def add(self, provider: str, session: str, result: TextResult) -> None:
        now = time.monotonic()
        self._refs[provider, session, result.ref_id] = (now + 1800, result.url)
        while self._refs and (len(self._refs) > 4096 or next(iter(self._refs.values()))[0] <= now):
            self._refs.popitem(last=False)

    def resolve(self, provider: str, session: str, ref: str) -> str:
        if ref.lower().startswith(("https://", "http://")):
            return ref
        entry = self._refs.get((provider, session, ref))
        if entry is None or entry[0] <= time.monotonic():
            raise RequestOptionError(
                "Unknown or expired page reference. Search again or use the URL.",
                parameter="ref_id",
            )
        return entry[1]


def _prepare_query(
    query: SearchQuery, allowed: tuple[str, ...], blocked: tuple[str, ...], count: int
) -> WebQuery:
    requested = domains(query.domains)
    if requested and allowed:
        # The narrower domain wins. Never turn an empty intersection into unrestricted search.
        requested = tuple(
            dict.fromkeys(
                [d for d in requested if matches_domain(d, allowed)]
                + [d for d in allowed if matches_domain(d, requested)]
            )
        )
        if not requested:
            raise RequestOptionError("Search domain outside allowed domains", parameter="domains")
    sites = requested or allowed
    if sites:
        sites = tuple(site for site in sites if not matches_domain(site, blocked))
        if not sites:
            raise RequestOptionError("Search domains are blocked", parameter="domains")
    return WebQuery(query.q, count, sites, blocked, query.recency)


def _page_text(content: str, operation: OpenPage | FindInPage, limit: int) -> str:
    """Use Markdown line numbers and find matches before clipping long lines."""
    if not content.strip():
        return "No readable content."
    if isinstance(operation, FindInPage):
        pattern = re.compile(re.escape(operation.pattern), re.IGNORECASE)
        excerpts = []
        previous_end = 0
        line = 0
        for match in pattern.finditer(content):
            if match.start() < previous_end:
                continue
            line += content.count("\n", previous_end, match.start())
            start = max(0, match.start() - min(180, limit // 4))
            end = match.end() + 240
            excerpts.append(f"L{line}: {content[start:end]}")
            if len(excerpts) == 16:
                break
            line += content.count("\n", match.start(), end)
            previous_end = end
        return "\n\n".join(excerpts)[:limit] or "No matching text found."

    # Keep the requested line visible even if a preceding line is very long.
    lines = content.split("\n")
    center = min(operation.lineno or 0, len(lines) - 1)
    before = []
    remaining = limit // 3
    for i in range(center - 1, max(-1, center - 13), -1):
        if len(lines[i]) + 12 > remaining:
            break
        before.append(f"L{i}: {lines[i]}")
        remaining -= len(before[-1]) + 1
    output = list(reversed(before))
    remaining = limit - sum(len(line) + 1 for line in output)
    for i in range(center, len(lines)):
        output.append(f"L{i}: {lines[i][:remaining]}")
        remaining -= len(output[-1]) + 1
        if remaining <= 0:
            break
    return "\n".join(output)[:limit]


def _source_prefix(ref: str, title: str, url: str, limit: int) -> str:
    """Keep the reference usable even when the URL is longer than the excerpt budget."""
    prefix = f"[{ref}] {title[: limit // 4]}\n"
    if len(prefix) + len(url) + 1 < limit * 3 // 4:
        prefix += f"{url}\n"
    return prefix


def _source_text(ref: str, title: str, url: str, text: str, limit: int) -> str:
    return (_source_prefix(ref, title, url, limit) + text)[:limit]


@router.post("/api/openai/v1/alpha/search")
async def alpha_search(
    body: AlphaSearchRequest, request: Request, model_router: Router = Depends(get_app_router)
) -> AlphaSearchResponse:
    """Handle standalone search independently from the main Responses provider."""
    access = body.settings.external_web_access
    if access is not True and access != "live":
        raise RequestOptionError(
            "Standalone search requires live web access", parameter="settings.external_web_access"
        )
    provider = search_provider(model_router)
    references: SearchReferences = request.app.state.search_references
    filters = body.settings.filters
    allowed = domains(filters.allowed_domains)
    blocked = domains(filters.blocked_domains)
    commands = body.commands
    result_count = {"low": 3, "medium": 5, "high": 10}[body.settings.search_context_size]
    queries = list(
        dict.fromkeys(
            _prepare_query(query, allowed, blocked, result_count) for query in commands.search_query
        )
    )
    reads = [
        (operation, references.resolve(provider.name, body.id, operation.ref_id))
        for operation in [*commands.open, *commands.find]
    ]
    if any(not allowed_url(url, allowed=allowed, blocked=blocked) for _, url in reads):
        raise RequestOptionError("Invalid or disallowed web URL", parameter="ref_id")
    fetcher = fetch_provider(provider) if reads else None
    if len(queries) > 1 and isinstance(provider, WebQueryValidator):
        for query in queries:
            provider.validate_web_query(query)

    turn = references.next_turn()
    max_chars = {"short": 6000, "medium": 14000, "long": 28000}[commands.response_length]
    budget = min(body.max_output_tokens * 3, max_chars)
    # Reserve space for every operation, including page reads after a large search.
    per_operation = max(1, (budget + 2) // (len(queries) + len(reads)) - 2)
    results: list[TextResult] = []
    sections: list[str] = []
    for query in queries:
        hits = usable_results(
            await provider.search_web(query), allowed=query.allowed_domains, blocked=blocked
        )[: query.count]
        if not hits:
            sections.append("No search results found."[:per_operation])
            continue
        per_hit = max(1, (per_operation + 2) // len(hits) - 2)
        for hit in hits:
            ref = f"turn{turn}search{len(results)}"
            title = hit.title[:300]
            snippet = hit.excerpt[:1600]
            results.append(TextResult(ref_id=ref, url=hit.url, title=title, snippet=snippet[:320]))
            sections.append(_source_text(ref, title, hit.url, snippet, per_hit))

    pages = {}
    for index, (operation, url) in enumerate(reads):
        if url not in pages:
            assert fetcher is not None
            pages[url] = await fetcher.fetch_page(url)
        page = pages[url]
        ref = f"turn{turn}view{index}"
        title = page.title[:300]
        prefix = _source_prefix(ref, title, url, per_operation)
        text = _page_text(page.content, operation, max(1, per_operation - len(prefix)))
        result = TextResult(ref_id=ref, url=url, title=title, snippet=text[:320])
        results.append(result)
        sections.append((prefix + text)[:per_operation])

    for result in results:
        references.add(provider.name, body.id, result)
    logger.info(
        "Web search completed client=codex queries=%d fetches=%d results=%d",
        len(queries),
        len(pages),
        len(results),
    )
    return AlphaSearchResponse(output="\n\n".join(sections)[:budget], results=results)
