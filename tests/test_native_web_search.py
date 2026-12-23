"""Native search requests from Codex, Antigravity and DSH with an offline HTTP backend."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from router_maestro.auth.repository import CredentialRepository
from router_maestro.auth.storage import ApiKeyCredential
from router_maestro.config import PrioritiesConfig, ProvidersConfig
from router_maestro.config.repository import RuntimeConfigRepository
from router_maestro.providers.base import BaseProvider
from router_maestro.providers.deepseek import DeepSeekProvider
from router_maestro.providers.http_executor import ProviderHttpClientPool
from router_maestro.providers.registry import ProviderRegistry, default_provider_registry
from router_maestro.providers.web_search import SearchResult, WebPage, WebQuery
from router_maestro.runtime.reasoning_capsule import ReasoningCapsuleCodec
from router_maestro.server.app import create_app

ALPHA = "/api/openai/v1/alpha/search"
GEMINI = "/api/gemini/v1beta/models/gemini-3.1-flash-lite:"
DSH_PREFIXES = ("/api/anthropic/v1/tools", "/v1/tools")
DSH_QUERY = {
    "query": "DSH site:example.org",
    "count": 10,
    "need_content": False,
    "ori_question": "private original question",
}
AUTH = {"Authorization": "Bearer rm-local-test"}
SEARCH = {"search_query": [{"q": "test query"}]}
AGY = {
    "tools": [{"googleSearch": {}}],
    "systemInstruction": {"role": "user", "parts": [{"text": "private instruction"}]},
    "contents": [{"role": "user", "parts": [{"text": "测试搜索 site:example.org"}]}],
    "generationConfig": {},
}
RESULTS = [
    {
        "title": "Example",
        "url": "https://example.org/article",
        "snippet": "Short",
        "summary": "网页内容，带有中文。",
        "date": "2026-12-12T00:00:00Z",
    },
    {"title": "Fallback", "url": "https://docs.example.org/page", "snippet": "Valid snippet"},
]


def alpha(commands: dict, *, session="client-a", access: bool | str = True, **settings) -> dict:
    return {
        "id": session,
        "model": "github-copilot/gpt-6.3-astra",
        "input": [{"type": "message", "role": "user", "content": "private session text"}],
        "commands": commands,
        "settings": {"external_web_access": access, "allowed_callers": ["direct"], **settings},
        "max_output_tokens": 10000,
    }


RETRIEVAL_REQUESTS = [
    (ALPHA, alpha(SEARCH)),
    (GEMINI + "generateContent", AGY),
    *((prefix + "/search", DSH_QUERY) for prefix in DSH_PREFIXES),
    *((prefix + "/fetch", {"url": RESULTS[0]["url"]}) for prefix in DSH_PREFIXES),
]


class Upstream:
    def __init__(self):
        self.calls: list[httpx.Request] = []
        self.results = RESULTS
        self.page = {"title": "Page", "content": "first\nsecond\nLAST ARTICLE"}
        self.failure: int | httpx.HTTPError | None = None
        self.messages_response: httpx.Response | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/models":
            return httpx.Response(200, json={"data": [{"id": "deepseek-flash"}]})
        self.calls.append(request)
        if isinstance(self.failure, httpx.HTTPError):
            raise self.failure
        if self.failure:
            return httpx.Response(self.failure, text="upstream-secret")
        assert request.method == "POST"
        assert request.url.host == "api.deepseek.com"
        if request.url.path == "/anthropic/v1/messages":
            assert request.headers["x-api-key"] == "private-deepseek-test"
            assert "authorization" not in request.headers
            assert self.messages_response is not None
            return self.messages_response
        assert request.headers["authorization"] == "Bearer private-deepseek-test"
        assert "x-api-key" not in request.headers
        assert "x-goog-api-key" not in request.headers
        if request.url.path == "/v1/tools/search":
            return httpx.Response(200, json={"results": self.results})
        assert request.url.path == "/v1/tools/fetch"
        return httpx.Response(200, json=self.page)


@pytest.fixture()
def service(tmp_path, monkeypatch, request) -> Iterator[tuple[TestClient, Upstream]]:
    from importlib import import_module

    upstream = Upstream()
    monkeypatch.setattr(
        import_module("router_maestro.server.app"), "setup_logging", lambda **_: None
    )
    monkeypatch.delenv("ROUTER_MAESTRO_TRACE", raising=False)
    monkeypatch.setenv("ROUTER_MAESTRO_API_KEY", "rm-local-test")
    monkeypatch.setattr("router_maestro.routing.router.load_providers_config", ProvidersConfig)
    # Leave no other provider available for model generation or fallback.
    mode = getattr(request, "param", "deepseek")
    provider = DeepSeekProvider()
    credential = ApiKeyCredential(key="private-deepseek-test") if mode != "missing" else None
    monkeypatch.setattr(provider.auth_manager, "get_credential", lambda name: credential)
    provider._http_client_pool = ProviderHttpClientPool(
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    )
    plugin = next(p for p in default_provider_registry().plugins if p.id == "deepseek")
    registry = ProviderRegistry((replace(plugin, factory=lambda: provider),))
    app = create_app(provider_registry=registry)
    repository = RuntimeConfigRepository(tmp_path / "priorities.json")
    if mode != "disabled":
        repository.write_compat(PrioritiesConfig.model_validate({"web_search": "deepseek"}))
    app.state.runtime_config_repository = repository
    app.state.reasoning_capsule_codec = ReasoningCapsuleCodec(bytes([62]) * 32)
    with TestClient(app) as client:
        yield client, upstream


@pytest.mark.parametrize("stream", [False, True])
def test_antigravity_native_search_returns_text_and_byte_aligned_sources(service, stream):
    client, upstream = service
    method = "streamGenerateContent?alt=sse" if stream else "generateContent"
    response = client.post(GEMINI + method, headers=AUTH, json=AGY)
    assert response.status_code == 200, response.text
    assert len(upstream.calls) == 1
    assert json.loads(upstream.calls[0].content) == {
        "query": "测试搜索 site:example.org",
        "count": 5,
        "need_content": False,
    }
    if stream:
        assert response.headers["content-type"].startswith("text/event-stream")
        data = json.loads(response.text.removeprefix("data: "))
    else:
        data = response.json()
    candidate = data["candidates"][0]
    text = candidate["content"]["parts"][0]["text"].encode()
    assert candidate["finishReason"] == "STOP"
    grounding = candidate["groundingMetadata"]
    assert grounding["webSearchQueries"] == ["测试搜索 site:example.org"]
    assert [c["web"]["uri"] for c in grounding["groundingChunks"]] == [r["url"] for r in RESULTS]
    for i, expected in enumerate(["网页内容，带有中文。", "Valid snippet"]):
        support = grounding["groundingSupports"][i]
        assert support["groundingChunkIndices"] == [i]
        segment = support["segment"]
        assert text[segment["startIndex"] : segment["endIndex"]].decode() == expected


def test_codex_native_search_open_find_and_ref_scope(service):
    client, upstream = service
    result = client.post(ALPHA, json=alpha(SEARCH), headers=AUTH)
    assert result.status_code == 200, result.text
    assert len(upstream.calls) == 1
    assert json.loads(upstream.calls[0].content) == {
        "query": "test query",
        "count": 5,
        "need_content": False,
    }
    data = result.json()
    hit = data["results"][0]
    assert hit["url"] == RESULTS[0]["url"] and hit["type"] == "text_result"
    ref = hit["ref_id"]
    assert ref in data["output"] and RESULTS[0]["summary"] in data["output"]
    open_page = {"open": [{"ref_id": ref}]}
    denied = client.post(ALPHA, json=alpha(open_page, session="client-b"), headers=AUTH)
    assert denied.status_code == 400
    assert len(upstream.calls) == 1
    opened = client.post(ALPHA, json=alpha(open_page), headers=AUTH)
    assert opened.status_code == 200, opened.text
    assert "second" in opened.json()["output"]
    assert json.loads(upstream.calls[1].content) == {"url": RESULTS[0]["url"]}
    page = opened.json()["results"][0]["ref_id"]
    found = client.post(
        ALPHA, json=alpha({"find": [{"ref_id": page, "pattern": "article"}]}), headers=AUTH
    )
    assert found.status_code == 200
    assert "LAST ARTICLE" in found.json()["output"]


@pytest.mark.parametrize("path,body", RETRIEVAL_REQUESTS)
def test_native_search_requires_rm_auth(service, path, body):
    client, upstream = service
    assert client.post(path, json=body).status_code == 401
    assert not upstream.calls


@pytest.mark.parametrize("service", ["missing", "disabled"], indirect=True)
@pytest.mark.parametrize("path,body", RETRIEVAL_REQUESTS)
def test_search_requires_opt_in_and_a_configured_key(service, path, body):
    client, upstream = service
    response = client.post(path, headers=AUTH, json=body)
    assert response.status_code == 503, response.text
    assert "error" in response.json()
    assert not upstream.calls


@pytest.mark.parametrize("access", [False, "cached", "indexed", "disabled", None, 1])
def test_restricted_codex_mode_does_not_access_live_web(service, access):
    client, upstream = service
    response = client.post(ALPHA, json=alpha(SEARCH, access=access), headers=AUTH)
    assert response.status_code in {400, 422}
    assert not upstream.calls


@pytest.mark.parametrize("path,body", RETRIEVAL_REQUESTS)
@pytest.mark.parametrize(
    "fault,expected",
    [
        (402, 402),
        (429, 429),
        (503, 503),
        (httpx.ReadTimeout("upstream-secret"), 504),
        (httpx.ConnectError("upstream-secret"), 502),
    ],
)
def test_retrieval_errors_are_safe_and_not_replayed(service, path, body, fault, expected):
    client, upstream = service
    upstream.failure = fault
    response = client.post(path, json=body, headers=AUTH)
    assert len(upstream.calls) == 1
    assert response.status_code == expected
    assert "error" in response.json()
    assert "upstream-secret" not in response.text
    assert "private-deepseek-test" not in response.text


@pytest.mark.parametrize("path,body", [(ALPHA, alpha(SEARCH)), (GEMINI + "generateContent", AGY)])
def test_invalid_upstream_records_and_empty_search(service, path, body):
    client, upstream = service
    upstream.results = [{"url": "private-value"}]
    response = client.post(path, json=body, headers=AUTH)
    assert response.status_code == 502
    assert "private-value" not in response.text
    upstream.results = []
    response = client.post(path, json=body, headers=AUTH)
    assert response.status_code == 200
    assert "No search results" in response.text
    if path == ALPHA:
        assert response.json()["results"] == []
    else:
        metadata = response.json()["candidates"][0]["groundingMetadata"]
        assert metadata["groundingChunks"] == metadata["groundingSupports"] == []


@pytest.mark.parametrize(
    "fields",
    [
        {"contents": [*AGY["contents"], *AGY["contents"]]},
        {"contents": [{"role": "user", "parts": [{"text": "hi", "thoughtSignature": "invalid"}]}]},
        {"contents": [{"role": "model", "parts": [{"text": "secret"}]}]},
        {"contents": [{"role": "user", "parts": [{"text": "   "}]}]},
        {"tools": [{"googleSearch": {}}, {"functionDeclarations": [{"name": "test"}]}]},
        {"tools": [{"googleSearch": {"imageSearch": {}}}]},
        {"toolConfig": {"functionCallingConfig": {"mode": "NONE"}}},
        {"generationConfig": {"responseMimeType": "application/json"}},
    ],
)
def test_unsupported_gemini_search_history_and_options_never_leave_rm(service, fields):
    client, upstream = service
    response = client.post(GEMINI + "generateContent", json=AGY | fields, headers=AUTH)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["status"] == "INVALID_ARGUMENT"
    assert not upstream.calls


def test_text_requests_and_declared_functions_are_not_search_requests(service):
    client, upstream = service
    for tools in ([], [{"functionDeclarations": [{"name": "search_web"}]}]):
        response = client.post(
            GEMINI + "generateContent", json={**AGY, "tools": tools}, headers=AUTH
        )
        # This isolated catalog deliberately lacks Neon, the normal Flash Lite target.
        assert response.status_code == 404
    assert not upstream.calls


@pytest.mark.parametrize(
    "commands",
    [
        {"search_query": [{"q": " "}]},
        {"search_query": [{"q": "x" * 10001}]},
        {"search_query": [{"q": "q"}] * 9},
        {"image_query": [{"q": "example"}]},
        {"search_query": [{"q": "q"}], "unsupported": []},
        {"find": [{"ref_id": "https://example.org", "pattern": ""}]},
        {},
    ],
)
def test_invalid_commands_do_not_issue_paid_requests(service, commands):
    client, upstream = service
    response = client.post(ALPHA, json=alpha(commands), headers=AUTH)
    assert response.status_code in (400, 422)
    assert "private session text" not in response.text
    assert not upstream.calls


def test_provider_validates_all_rendered_queries_before_any_paid_request(service):
    client, upstream = service
    commands = {"search_query": [{"q": "first"}, {"q": "x" * 9999, "domains": ["example.org"]}]}
    response = client.post(ALPHA, json=alpha(commands), headers=AUTH)
    assert response.status_code == 400
    assert not upstream.calls


def test_domain_controls_apply_to_search_and_results(service):
    client, upstream = service
    upstream.results = [
        *RESULTS,
        {"url": "https://notexample.org/", "title": "False positive"},
        {"url": "https://foo.private.example.org/", "title": "Blocked"},
        {"url": "http://127.0.0.1/", "title": "Local"},
        RESULTS[1],
    ]
    body = alpha(
        {
            "search_query": [
                {"q": "example", "domains": ["example.org", "unrelated.org"], "recency": 7}
            ]
        },
        access="live",
        search_context_size="high",
        user_location={"country": "CN"},
        filters={"allowed_domains": ["EXAMPLE.ORG"], "blocked_domains": ["private.example.org"]},
    )
    response = client.post(ALPHA, headers=AUTH, json=body)
    assert response.status_code == 200, response.text
    assert [r["url"] for r in response.json()["results"]] == [r["url"] for r in RESULTS]
    after = (datetime.now(UTC).date() - timedelta(days=7)).isoformat()
    assert json.loads(upstream.calls[0].content) == {
        "query": f"example site:example.org -site:private.example.org after:{after}",
        "count": 10,
        "need_content": False,
    }


def test_narrower_domain_wins_and_empty_intersection_is_rejected(service):
    client, upstream = service
    body = alpha(
        {"search_query": [{"q": "test", "domains": ["example.org"]}]},
        filters={"allowed_domains": ["docs.example.org"]},
    )
    response = client.post(ALPHA, headers=AUTH, json=body)
    assert response.status_code == 200
    assert [r["url"] for r in response.json()["results"]] == [RESULTS[1]["url"]]
    body["settings"]["filters"]["allowed_domains"] = ["other.org"]
    assert client.post(ALPHA, headers=AUTH, json=body).status_code == 400
    assert len(upstream.calls) == 1


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org.attacker.com/",
        "https://example.org@private.example.org/",
        "http://localhost",
        "http://127.0.0.1",
        "http://[::1]/",
        "http://10.1.1.1/",
        "file:///tmp/example",
        "https://name:pass@example.org/",
        "https://example.org:87654",
        "https://example.org\\@example.org",
        "unknown-ref",
        "https://blocked.example.org",
    ],
)
def test_preflight_all_operations_before_sending_any(service, url):
    client, upstream = service
    body = alpha(
        {**SEARCH, "open": [{"ref_id": url}]},
        filters={"allowed_domains": ["example.org"], "blocked_domains": ["blocked.example.org"]},
    )
    response = client.post(ALPHA, headers=AUTH, json=body)
    assert response.status_code == 400, response.text
    assert not upstream.calls


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost/a",
        "http://[::1]/",
        "http://name:pw@example.com",
        "http://0x7f.0.0.0x1/",
        "http://127.0x1/",
        "http://0xa9.0xfe.0xa9.0xfe/latest/meta-data/",
        "http://0177.0.0.0x1/",
        "https://example.org.../a",
    ],
)
def test_reject_local_or_credentialed_fetches_without_domain_filters(service, url):
    client, upstream = service
    response = client.post(ALPHA, json=alpha({"open": [{"ref_id": url}]}), headers=AUTH)
    assert response.status_code == 400
    assert not upstream.calls


def test_multiple_allowed_domains_parenthesize_or_clause(service):
    client, upstream = service
    body = alpha(
        {
            "search_query": [
                {
                    "q": "python release",
                    "domains": ["example.org", "docs.example.org"],
                    "recency": 7,
                }
            ]
        },
        filters={"blocked_domains": ["private.example.org"]},
    )
    response = client.post(ALPHA, headers=AUTH, json=body)
    assert response.status_code == 200, response.text
    after = (datetime.now(UTC).date() - timedelta(days=7)).isoformat()
    assert json.loads(upstream.calls[0].content) == {
        "query": (
            "python release (site:example.org OR site:docs.example.org) "
            f"-site:private.example.org after:{after}"
        ),
        "count": 5,
        "need_content": False,
    }


def test_alpha_search_preserves_structured_titles_and_open_target_line(service):
    client, upstream = service
    long_title = "Detailed Documentation Title For Structured Result"
    upstream.results = [
        {"title": long_title, "url": f"https://example.org/p{i}", "snippet": "body " * 20}
        for i in range(10)
    ]
    tight = {
        **alpha(
            {"search_query": [{"q": f"q{i}"} for i in range(8)], "response_length": "short"},
            search_context_size="high",
        ),
        "max_output_tokens": 200,
    }
    search_resp = client.post(ALPHA, headers=AUTH, json=tight)
    assert search_resp.status_code == 200, search_resp.text
    search_data = search_resp.json()
    assert len(search_data["output"]) <= 600
    assert search_data["results"][0]["title"] == long_title

    long_url = "https://example.org/" + ("segment/" * 18) + "page"
    upstream.page = {
        "title": "A" * 120,
        "content": "\n".join([f"preceding context line {i}" for i in range(20)] + ["TARGET LINE"]),
    }
    open_body = {
        **alpha({"open": [{"ref_id": long_url, "lineno": 20}]}),
        "max_output_tokens": 140,
    }
    open_resp = client.post(ALPHA, headers=AUTH, json=open_body)
    assert open_resp.status_code == 200, open_resp.text
    assert "L20: TARGET LINE" in open_resp.json()["output"]


def test_nullable_wire_fields_and_empty_or_long_ori_question(service):
    client, upstream = service
    upstream.results = [
        {
            "title": None,
            "url": "https://example.org/null-fields",
            "snippet": "Only snippet",
            "summary": None,
            "date": None,
        }
    ]
    upstream.page = {"title": None, "content": "page body"}

    # DSH may send empty or very long ori_question; RM discards it without rejecting.
    for ori_question in ("", "p" * 20000):
        resp = client.post(
            "/v1/tools/search",
            json={"query": "nullable test", "ori_question": ori_question},
            headers=AUTH,
        )
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "results": [
                {
                    "title": "",
                    "url": "https://example.org/null-fields",
                    "snippet": "Only snippet",
                    "summary": "",
                    "date": None,
                }
            ]
        }

    # Codex/serde clients may emit explicit null for optional defaulted fields.
    alpha_nulls = {
        "id": "client-nulls",
        "commands": {
            "search_query": [{"q": "nullable test"}],
            "open": None,
            "find": None,
            "response_length": None,
        },
        "settings": {
            "external_web_access": True,
            "filters": None,
            "search_context_size": None,
        },
        "max_output_tokens": None,
    }
    alpha_resp = client.post(ALPHA, json=alpha_nulls, headers=AUTH)
    assert alpha_resp.status_code == 200, alpha_resp.text
    assert alpha_resp.json()["results"][0]["title"] == ""

    fetch_resp = client.post(
        "/v1/tools/fetch", json={"url": "https://example.org/null-fields"}, headers=AUTH
    )
    assert fetch_resp.status_code == 200, fetch_resp.text
    assert fetch_resp.json() == {"title": "", "content": "page body"}


def test_duplicate_fetches_are_coalesced_and_find_spans_wrapping(service):
    client, upstream = service
    url = RESULTS[0]["url"]
    upstream.page["content"] = "x" * 238 + "Crossover" + "y" * 16000 + "实际内容"
    body = alpha(
        {
            "open": [{"ref_id": url, "lineno": 0}],
            "find": [
                {"ref_id": url, "pattern": "CROSSOVER"},
                {"ref_id": url, "pattern": "实际内容"},
            ],
        }
    )
    response = client.post(ALPHA, json=body, headers=AUTH)
    assert response.status_code == 200
    assert len(upstream.calls) == 1
    assert "No matching" not in response.json()["output"]
    assert "实际内容" in response.json()["output"]


def test_reference_expiry_and_policy_rechecks(service, monkeypatch):
    client, upstream = service
    data = client.post(ALPHA, json=alpha(SEARCH), headers=AUTH).json()
    ref_id = data["results"][0]["ref_id"]
    open_page = {"open": [{"ref_id": ref_id}]}
    blocked = alpha(open_page, filters={"blocked_domains": ["example.org"]})
    assert client.post(ALPHA, json=blocked, headers=AUTH).status_code == 400
    monkeypatch.setattr(
        "router_maestro.server.routes.web_search.time",
        type("Clock", (), {"monotonic": lambda: float("inf")}),
    )
    assert client.post(ALPHA, json=alpha(open_page), headers=AUTH).status_code == 400
    assert len(upstream.calls) == 1


def test_batch_deduplicates_queries_and_preserves_each_usable_result(service):
    client, upstream = service
    upstream.results = [{**item, "summary": "summary" * 500} for item in RESULTS]
    url = RESULTS[0]["url"]
    commands = {
        "search_query": [{"q": "a"}, {"q": "a"}, {"q": "b"}],
        "open": [{"ref_id": url}],
        "find": [{"ref_id": url, "pattern": "LAST"}],
        "response_length": "short",
    }
    response = client.post(ALPHA, json=alpha(commands), headers=AUTH)
    assert response.status_code == 200, response.text
    assert [r.url.path for r in upstream.calls] == [
        "/v1/tools/search",
        "/v1/tools/search",
        "/v1/tools/fetch",
    ]
    output = response.json()["output"]
    assert len(output) <= 6000 and "LAST ARTICLE" in output
    assert all(r["ref_id"] in output for r in response.json()["results"])


def test_gemini_result_deduplication_and_browser_unsafe_links(service):
    client, upstream = service
    upstream.results = [
        RESULTS[0],
        *RESULTS,
        {"url": "javascript:alert(1)", "title": "invalid"},
        {"url": "https://example.org:pw@other.org/", "title": "secret"},
    ]
    response = client.post(
        GEMINI + "generateContent", json=AGY, headers={"x-goog-api-key": "rm-local-test"}
    )
    assert response.status_code == 200
    metadata = response.json()["candidates"][0]["groundingMetadata"]
    assert len(metadata["groundingChunks"]) == 2
    assert len(metadata["groundingSupports"]) == 2
    assert "javascript:" not in response.text and "secret" not in response.text


def test_fetch_error_is_not_turned_into_an_empty_page(service):
    client, upstream = service
    upstream.failure = 404
    body = alpha({"open": [{"ref_id": "https://example.org/not-found"}]})
    response = client.post(ALPHA, json=body, headers=AUTH)
    assert response.status_code == 404
    assert "upstream-secret" not in response.text
    assert len(upstream.calls) == 1


def test_large_upstream_response_is_bounded(service, monkeypatch):
    client, upstream = service
    monkeypatch.setattr("router_maestro.providers.deepseek._MAX_TOOL_RESPONSE_BYTES", 100)
    response = client.post(ALPHA, json=alpha(SEARCH), headers=AUTH)
    assert response.status_code == 502
    assert "too large" in response.json()["error"]["message"]
    assert len(upstream.calls) == 1


def test_whole_domain_and_line_filters_and_multiple_queries(service):
    client, upstream = service
    upstream.page["content"] = "x" * 100000 + "\nline of interest\n" + "y" * 200
    commands = {"open": [{"ref_id": "https://docs.example.org/page", "lineno": 1}]}
    response = client.post(
        ALPHA, json=alpha(commands, filters={"allowed_domains": ["example.org"]}), headers=AUTH
    )
    assert response.status_code == 200
    assert "L1: line of interest" in response.json()["output"]
    assert len(upstream.calls) == 1


def test_search_logs_omit_session_content_and_page_urls(service, caplog):
    import logging

    client, upstream = service
    with caplog.at_level(logging.INFO):
        assert client.post(ALPHA, json=alpha(SEARCH), headers=AUTH).status_code == 200
        assert client.post(GEMINI + "generateContent", json=AGY, headers=AUTH).status_code == 200
    assert len(upstream.calls) == 2
    for private in (
        "private session text",
        "private instruction",
        "测试搜索",
        "test query",
        "private-deepseek-test",
        "example.org/article",
        "client-a",
    ):
        assert private not in caplog.text


@pytest.mark.parametrize("prefix", DSH_PREFIXES)
def test_dsh_direct_search_and_fetch_preserve_sources_and_only_send_tool_fields(
    service, prefix, caplog
):
    import logging

    client, upstream = service
    headers = {"x-api-key": "rm-local-test", "x-deepseek-harness-session-id": "private-session"}
    upstream.results = [*RESULTS, RESULTS[0], {"url": "http://127.0.0.1/", "title": "local"}]
    with caplog.at_level(logging.INFO):
        search = client.post(prefix + "/search", json=DSH_QUERY, headers=headers)
        assert search.status_code == 200, search.text
        # DSH requires a date field even if the upstream omitted the publication time.
        assert search.json() == {
            "results": [RESULTS[0], {**RESULTS[1], "summary": "", "date": None}]
        }
        url = search.json()["results"][0]["url"]
        fetch = client.post(prefix + "/fetch", json={"url": url}, headers=headers)
        assert fetch.status_code == 200 and fetch.json() == upstream.page
    assert [r.url.path for r in upstream.calls] == ["/v1/tools/search", "/v1/tools/fetch"]
    assert [json.loads(r.content) for r in upstream.calls] == [
        {"query": DSH_QUERY["query"], "count": 10, "need_content": False},
        {"url": url},
    ]
    assert all("x-deepseek-harness-session-id" not in r.headers for r in upstream.calls)
    for private in ("private-session", DSH_QUERY["ori_question"], DSH_QUERY["query"], url):
        assert private not in caplog.text


@pytest.mark.parametrize("prefix", DSH_PREFIXES)
def test_dsh_direct_search_defaults_limit_and_empty_results(service, prefix):
    client, upstream = service
    path = prefix + "/search"
    result = client.post(path, json={"query": "测试", "count": 1}, headers=AUTH)
    assert result.status_code == 200 and result.json() == {"results": RESULTS[:1]}
    assert json.loads(upstream.calls[0].content)["count"] == 1
    upstream.results = []
    result = client.post(path, json={"query": "测试"}, headers=AUTH)
    assert result.status_code == 200 and result.json() == {"results": []}
    assert json.loads(upstream.calls[1].content)["count"] == 10


@pytest.mark.parametrize("prefix", DSH_PREFIXES)
@pytest.mark.parametrize(
    "op,body",
    [
        ("search", {"query": "   "}),
        ("search", {"query": "x" * 10001}),
        ("search", {"query": "x", "count": 0}),
        ("search", {"query": "x", "count": 51}),
        ("search", {"query": "x", "count": True}),
        ("search", {"query": "x", "need_content": True}),
        ("search", {"query": "x", "messages": ["private-value"]}),
        ("fetch", {"url": "http://localhost/"}),
        ("fetch", {"url": "http://[::1]/"}),
        ("fetch", {"url": "https://user:private-value@example.org"}),
        ("fetch", {"url": "file:///etc/hosts"}),
    ],
)
def test_dsh_invalid_search_and_fetch_do_not_leave_rm(service, prefix, op, body):
    client, upstream = service
    response = client.post(f"{prefix}/{op}", json=body, headers=AUTH)
    assert response.status_code in (400, 422)
    assert "error" in response.json() and "private-value" not in response.text
    if prefix.startswith("/api/anthropic"):
        assert response.status_code == 400
        assert response.json()["type"] == "error"
    assert not upstream.calls


@pytest.mark.parametrize("service", ["disabled", "deepseek"], indirect=True)
@pytest.mark.parametrize("model", ["deepseek-v4-flash", "deepseek/deepseek-flash"])
def test_dsh_messages_native_search_passes_through_without_a_second_retrieval(service, model):
    client, upstream = service
    query = "Perform a web search for the query: test"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": query}]}],
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
        "thinking": {"type": "disabled"},
        "max_tokens": 4096,
    }
    source = {"type": "web_search_result", "title": "Example", "url": RESULTS[0]["url"]}
    blocks = [
        {
            "type": "server_tool_use",
            "id": "srv_1",
            "name": "web_search",
            "input": {"query": "test"},
        },
        {"type": "web_search_tool_result", "tool_use_id": "srv_1", "content": [source]},
        {
            "type": "text",
            "text": "Result.",
            "citations": [
                {
                    "type": "web_search_result_location",
                    "url": source["url"],
                    "title": source["title"],
                    "cited_text": "Source excerpt.",
                }
            ],
        },
    ]
    usage = {
        "input_tokens": 90,
        "output_tokens": 6,
        "server_tool_use": {"web_search_requests": 1, "tool_search": 1},
    }
    upstream.messages_response = httpx.Response(
        200,
        json={
            "id": "msg_search",
            "type": "message",
            "role": "assistant",
            "model": "deepseek-flash",
            "content": blocks,
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": usage,
        },
    )
    response = client.post(
        "/api/anthropic/v1/messages",
        headers={"x-api-key": "rm-local-test", "anthropic-version": "2023-06-01"},
        json=body,
    )
    assert response.status_code == 200, response.text
    assert response.json()["content"] == blocks and response.json()["usage"] == usage
    assert len(upstream.calls) == 1
    assert upstream.calls[0].url.path == "/anthropic/v1/messages"
    assert json.loads(upstream.calls[0].content) == {
        **body,
        "model": "deepseek-flash",
        "stream": False,
    }


def test_provider_discovery_switch_and_disconnect_across_clients(tmp_path, monkeypatch):
    from importlib import import_module

    monkeypatch.setenv("ROUTER_MAESTRO_API_KEY", "rm-local-test")
    monkeypatch.setattr(
        import_module("router_maestro.server.app"), "setup_logging", lambda **_: None
    )
    monkeypatch.setattr("router_maestro.routing.router.load_providers_config", ProvidersConfig)
    credentials = CredentialRepository(tmp_path / "auth.json")
    monkeypatch.setattr(
        "router_maestro.server.routes.admin.CredentialRepository", lambda: credentials
    )
    queries: list[WebQuery] = []
    urls = []
    upstream = Upstream()

    class ModelOnly(BaseProvider):
        name = "model-only"

        async def list_models(self):
            return []

        def is_authenticated(self):
            return True

    class SearchOnly(ModelOnly):
        name = "index"

        async def search_web(self, query: WebQuery):
            queries.append(query)
            return [SearchResult.model_validate(item) for item in RESULTS]

    class Alternative(SearchOnly):
        name = "alternative"

        async def fetch_page(self, url: str) -> WebPage:
            urls.append(url)
            return WebPage(title="Alternative", content="Example text")

    def deepseek():
        instance = DeepSeekProvider()
        instance.auth_manager.repository = credentials
        instance._http_client_pool = ProviderHttpClientPool(
            lambda: httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        )
        return instance

    ds = next(p for p in default_provider_registry().plugins if p.id == "deepseek")
    registry = ProviderRegistry((replace(ds, factory=deepseek),))
    for cls in (ModelOnly, SearchOnly, Alternative):
        auth = replace(ds.auth, provider=cls.name, display_name=cls.__name__)
        registry = registry.with_plugins(
            replace(ds, id=cls.name, factory=cls, auth=auth, endpoints=())
        )
    app = create_app(provider_registry=registry)
    app.state.runtime_config_repository = RuntimeConfigRepository(tmp_path / "priorities.json")
    app.state.reasoning_capsule_codec = ReasoningCapsuleCodec(bytes([33]) * 32)
    catalog = "/api/admin/web-search/providers"
    priorities = "/api/admin/priorities"
    with TestClient(app) as client:
        assert client.get(catalog).status_code == 401
        client.headers.update(AUTH)

        def select(provider, status=200):
            config = client.get(priorities).json()
            changed = client.patch(priorities, json={**config, "web_search": provider})
            assert changed.status_code == status, changed.text
            if status != 200:
                assert client.get(priorities).json() == config

        options = [
            {"id": "index", "display_name": "SearchOnly", "supports_fetch": False},
            {"id": "alternative", "display_name": "Alternative", "supports_fetch": True},
        ]
        assert client.get(catalog).json() == {"providers": options}
        for invalid in ("deepseek", "model-only", "absent", "a/b", " "):
            select(invalid, 422)
        login = {"provider": "deepseek", "api_key": "private-deepseek-test"}
        assert client.post("/api/admin/auth/login", json=login).status_code == 200
        ds_option = {"id": "deepseek", "display_name": "DeepSeek", "supports_fetch": True}
        assert client.get(catalog).json() == {"providers": [ds_option, *options]}
        assert client.get(priorities).json()["web_search"] == "disabled"
        select("deepseek")
        assert client.post("/v1/tools/search", json=DSH_QUERY).status_code == 200
        assert len(upstream.calls) == 1
        assert client.delete("/api/admin/auth/deepseek").status_code == 200
        assert client.get(catalog).json() == {"providers": options}
        config = client.get(priorities).json()
        assert config["web_search"] == "deepseek"
        config["beta_strip"] = ["extra"]
        assert client.patch(priorities, json=config).status_code == 200
        assert client.post(ALPHA, json=alpha(SEARCH)).status_code == 503
        assert not queries

        select("index")
        url = RESULTS[0]["url"]
        mixed = alpha({**SEARCH, "open": [{"ref_id": url}]})
        assert client.post(ALPHA, json=mixed).status_code == 503
        assert client.post("/v1/tools/fetch", json={"url": url}).status_code == 503
        assert not queries
        result = client.post(ALPHA, json=alpha(SEARCH))
        assert result.status_code == 200
        ref = result.json()["results"][0]["ref_id"]
        assert queries.pop() == WebQuery("test query", 5)

        select("alternative")
        assert client.post(ALPHA, json=alpha({"open": [{"ref_id": ref}]})).status_code == 400
        assert not urls
        commands = {
            "search_query": [{"q": "raw terms", "domains": ["docs.example.org"], "recency": 3}],
            "open": [{"ref_id": url}],
        }
        filters = {"allowed_domains": ["example.org"], "blocked_domains": ["internal.example.org"]}
        response = client.post(ALPHA, json=alpha(commands, filters=filters))
        assert response.status_code == 200 and "Example text" in response.json()["output"]
        assert queries.pop() == WebQuery(
            "raw terms", 5, ("docs.example.org",), ("internal.example.org",), 3
        )
        assert urls == [url]
        assert client.post(GEMINI + "generateContent", json=AGY).status_code == 200
        assert queries.pop() == WebQuery("测试搜索 site:example.org", 5)
        assert client.post(DSH_PREFIXES[0] + "/search", json=DSH_QUERY).status_code == 200
        assert queries.pop() == WebQuery(DSH_QUERY["query"], 10)
        assert client.post(DSH_PREFIXES[0] + "/fetch", json={"url": url}).status_code == 200
        assert urls == [url, url]
        select("disabled")
        assert client.post(ALPHA, json=alpha(SEARCH)).status_code == 503
        assert len(upstream.calls) == 1 and not queries
