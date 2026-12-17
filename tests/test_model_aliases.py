"""Context-scoped aliases and their interaction with the real catalog."""

import asyncio
import json

import pytest

from router_maestro.config import ContextConfig, PrioritiesConfig
from router_maestro.config.contexts import default_model_aliases
from router_maestro.config.repository import ModelAliasRepository, RuntimeConfigConflictError
from router_maestro.providers.base import BaseProvider, ModelInfo, ProviderError
from router_maestro.routing.capabilities import Operation
from router_maestro.routing.generation_plan import plan_generation_route
from router_maestro.routing.router import Router
from router_maestro.utils.cache import TTLCache


class _Provider(BaseProvider):
    def __init__(self, name: str, *ids: str):
        self.name = name
        self.ids = ids

    def is_authenticated(self):
        return True

    async def list_models(self):
        return [ModelInfo(id=key, name=key, provider=self.name) for key in self.ids]

    async def chat_completion(self, request):
        raise AssertionError("routing must not generate a completion")


def _router(aliases=None):
    router = Router.__new__(Router)
    providers = [
        _Provider("github-copilot", "gemini-4-neon", "gpt-6-luna"),
        _Provider("custom", "gemini-4-neon", "gpt-4o", "org/nested-v1", "claude-4-20251101"),
    ]
    router.providers = {p.name: p for p in providers}
    router._managed_generation = True
    router._models_cache = {}
    router._models_cache_ttl = TTLCache(300)
    router._priorities_cache = TTLCache(300)
    router._priorities_cache.set(PrioritiesConfig(priorities=["custom/gemini-4-neon"]))
    router._fuzzy_cache = {}
    router._model_aliases = default_model_aliases() if aliases is None else aliases
    return router


def test_contexts_seed_independent_defaults_and_respect_explicit_deletion():
    first = ContextConfig(endpoint="https://one.invalid")
    second = ContextConfig(endpoint="https://two.invalid")
    assert first.model_aliases["codex-auto-review"] == "github-copilot/gpt-6-luna"
    first.model_aliases.clear()
    assert second.model_aliases == default_model_aliases()
    assert ContextConfig.model_validate_json(first.model_dump_json()).model_aliases == {}


def test_alias_revision_preserves_unrelated_context_and_key(tmp_path):
    path = tmp_path / "contexts.json"
    original = {
        "current": "other",
        "contexts": {
            "local": {"endpoint": "http://localhost:8080", "api_key": "local-key"},
            "other": {"endpoint": "https://elsewhere.invalid", "model_aliases": {"a": "b/c"}},
        },
    }
    path.write_text(json.dumps(original))
    store = ModelAliasRepository(path)
    initial = store.read()
    assert initial.model_aliases == default_model_aliases()
    assert "local-key" not in repr(initial)
    updated = store.compare_and_swap(initial.revision, {})
    assert updated.revision != initial.revision
    assert ModelAliasRepository(path).read().model_aliases == {}
    expected = json.loads(json.dumps(original))
    expected["contexts"]["local"]["model_aliases"] = {}
    assert json.loads(path.read_text()) == expected
    with pytest.raises(RuntimeConfigConflictError):
        store.compare_and_swap(initial.revision, {"work": "a/b"})
    assert store.read() == updated


def test_invalid_context_file_is_not_overwritten_or_logged(tmp_path):
    path = tmp_path / "contexts.json"
    raw = '{"contexts":{"local":{"endpoint":{"invalid":"private-value"}}}}'
    path.write_text(raw)
    store = ModelAliasRepository(path)
    with pytest.raises(ValueError) as error:
        store.compare_and_swap("0" * 64, {})
    assert "private-value" not in str(error.value)
    assert path.read_text() == raw


@pytest.mark.parametrize("query", ["work-buddy", "Work.Buddy", "WORK BUDDY", "work-budy"])
async def test_alias_pins_target_across_routing_entry_points(query):
    router = _router({"work-buddy": "github-copilot/gemini-4-neon"})
    plan = await plan_generation_route(router, query)
    assert plan.primary.model.qualified_id == "github-copilot/gemini-4-neon"
    assert plan.explicit
    assert (await router.plan_route(query, Operation.CHAT)).primary.model == plan.primary.model
    assert (await router._resolve_provider(query))[:2] == ("github-copilot", "gemini-4-neon")
    info = await router.get_model_info(query)
    assert info is not None and info.provider == "github-copilot"
    assert not any(m.id == "work-buddy" for m in await router.list_models())


@pytest.mark.parametrize("suffix", ["", "-preview"])
async def test_default_flash_lite_handles_both_client_spellings(suffix):
    plan = await plan_generation_route(_router(), f"gemini-3.1-flash-lite{suffix}")
    assert plan.primary.model.qualified_id == "github-copilot/gemini-4-neon"


async def test_alias_cannot_override_catalog_after_refresh_or_match_another_provider():
    router = _router({"work-buddy": "github-copilot/gemini-4-neon"})
    provider = router.providers["custom"]
    assert (await plan_generation_route(router, "work-buddy")).primary.provider != provider
    assert isinstance(provider, _Provider)
    provider.ids += ("Work.Buddy",)
    router._models_cache_ttl.clear()
    for query in ("work-buddy", "Work.Buddy", "custom/Work.Buddy", "work-budy"):
        assert (await plan_generation_route(router, query)).primary.provider == provider
    with pytest.raises(ProviderError):
        await plan_generation_route(router, "unknown/work-buddy")


@pytest.mark.parametrize("query", ["work-buddy", "WORK.BUDDY", "work-budy"])
async def test_unavailable_target_never_fuzzy_matches_a_substitute(query):
    router = _router({"work-buddy": "github-copilot/gemini-4-neonn"})
    with pytest.raises(ProviderError) as exc:
        await plan_generation_route(router, query)
    assert exc.value.status_code == 404
    assert await router.get_model_info(query) is None


async def test_ambiguous_aliases_fail_instead_of_using_order():
    router = _router({"support-red": "custom/gpt-4o", "support-bed": "github-copilot/gpt-6-luna"})
    with pytest.raises(ProviderError) as exc:
        await plan_generation_route(router, "support-led")
    assert exc.value.status_code == 400
    assert await router.get_model_info("support-led") is None


@pytest.mark.parametrize("name", ["local-rocket", "local.rocket", "LOCAL ROCKET"])
async def test_catalog_id_beats_closely_matching_alias(name):
    router = _router({"local-rockets": "custom/gpt-4o"})
    router.providers["other"] = _Provider("other", "local-rocket")
    assert (await plan_generation_route(router, name)).primary.model.qualified_id == (
        "other/local-rocket"
    )


async def test_fuzzy_model_and_alias_tie_and_real_namespaced_model():
    router = _router({"support-red": "custom/gpt-4o"})
    router.providers["other"] = _Provider("other", "support-bed")
    with pytest.raises(ProviderError) as tie:
        await plan_generation_route(router, "support-led")
    assert tie.value.status_code == 400
    assert (await plan_generation_route(router, "support-red")).primary.model.qualified_id == (
        "custom/gpt-4o"
    )
    # Bare queries can address a provider model with its own upstream namespace.
    router = _router({"nested-v1000": "custom/gpt-4o"})
    router.providers["other"] = _Provider("other", "acme-org/nested-v1")
    assert (await plan_generation_route(router, "nested-v1")).primary.model.qualified_id == (
        "other/acme-org/nested-v1"
    )


async def test_preview_alias_only_supplies_missing_stable_spelling():
    aliases = {"scribe-preview": "custom/gpt-4o", "scribe": "github-copilot/gpt-6-luna"}
    router = _router(aliases)
    assert (await plan_generation_route(router, "scribe")).primary.model.qualified_id == (
        "github-copilot/gpt-6-luna"
    )
    assert (await plan_generation_route(router, "scribe-preview")).primary.model.qualified_id == (
        "custom/gpt-4o"
    )
    router.providers["native"] = _Provider("native", "scribe")
    router._models_cache_ttl.clear()
    assert (await plan_generation_route(router, "scribe")).primary.model.provider == "native"


async def test_invalid_or_foreign_prefix_never_enters_global_alias_scope():
    router = _router({"help-buddy": "custom/gpt-4o"})
    for name in ("/help-buddy", "unknown/help-buddy", "custom//help-buddy"):
        with pytest.raises(ProviderError):
            await plan_generation_route(router, name)


async def test_deepseek_default_can_be_removed_without_changing_the_model():
    router = _router()
    router.providers["deepseek"] = _Provider("deepseek", "deepseek-flash")
    router.providers["other"] = _Provider("other", "deepseek-flash")
    router._priorities_cache.set(PrioritiesConfig(priorities=["other/deepseek-flash"]))
    for query in ("deepseek-flash", "DEEPSEEK-FLASH", "deepseek.flash", "deepseek flash"):
        assert (await plan_generation_route(router, query)).primary.model.provider == "deepseek"
    router._model_aliases = {"DeepSeek-Flash": "deepseek/deepseek-flash"}
    assert (
        await plan_generation_route(router, "deepseek-flash")
    ).primary.model.provider == "deepseek"
    router._model_aliases = {}
    assert (await plan_generation_route(router, "deepseek-flash")).primary.model.provider == "other"
    await router.validate_aliases({"deepseek-flash": "deepseek/deepseek-flash"}, {})


@pytest.mark.parametrize(
    "bad",
    [
        {"gpt-4o": "github-copilot/gpt-6-luna"},
        {"GPT.4O": "custom/gpt-4o"},
        {"CUSTOM/GPT-4O": "custom/org/nested-v1"},
        {"org/nested-v1": "custom/gpt-4o"},
        {"claude-4": "custom/gpt-4o"},
        {"router-maestro": "custom/gpt-4o"},
        {"ROUTER.MAESTRO[1m]": "custom/gpt-4o"},
        {"test": "custom/gpt-4o"},
        {"my model": "custom/gpt-4o", "my-model": "custom/org/nested-v1"},
        {"": "custom/gpt-4o"},
        {"invalid/": "custom/gpt-4o"},
        {"custom/other": "github-copilot/gpt-6-luna"},
        {"my-model": "gpt-4o"},
        {"my-model": "custom/missing"},
        {"my-model": "router-maestro"},
        {"my-model": "custom/gpt-4oo"},
    ],
)
async def test_invalid_edits_fail_before_any_write(bad):
    router = _router()
    with pytest.raises(ValueError):
        await router.validate_aliases(bad, {})


async def test_mapping_updates_include_unavailable_defaults_and_nested_ids():
    router = _router()
    previous = default_model_aliases()
    aliases = {**previous, "friendly": "custom/org/nested-v1"}
    await router.validate_aliases(aliases, previous)
    router._model_aliases = aliases
    plan = await plan_generation_route(router, "friendly")
    assert plan.primary.model.qualified_id == "custom/org/nested-v1"


async def test_deleted_pins_still_resolve_live_deepseek_ids():
    router = _router({})
    router.providers["deepseek"] = _Provider("deepseek", "deepseek-flash", "deepseek-v4-pro")
    for name in ("deepseek-flash", "deepseek-v4-pro"):
        plan = await plan_generation_route(router, name)
        assert plan.primary.model.qualified_id == f"deepseek/{name}"
        assert not plan.explicit


async def test_management_edit_rebuilds_once_and_preserves_old_generation(tmp_path):
    from fastapi import HTTPException

    from router_maestro.config.contexts import ModelAliases
    from router_maestro.routing.router import RouterOwner
    from router_maestro.server.routes.admin import get_model_aliases, update_model_aliases

    store = ModelAliasRepository(tmp_path / "contexts.json")

    def build(_snapshot):
        instance = _router()
        instance._close_lock = asyncio.Lock()
        instance._closed = False
        instance._closed_provider_ids = set()
        instance.alias_repository = store
        instance._model_aliases = None
        instance._providers_ttl = TTLCache(300)
        instance._providers_ttl.set(True)
        return instance

    owner = RouterOwner(build)
    await owner.start()
    try:
        async with await owner.acquire() as old:
            before = await get_model_aliases(old.router)
            # The old lease has not selected a model yet when the edit arrives.
            request = ModelAliases(
                revision=before.revision, model_aliases={"codex-auto-review": "custom/gpt-4o"}
            )
            after = await update_model_aliases(request, old.router, owner)
            assert after.revision != before.revision
            assert (
                await plan_generation_route(old.router, "codex-auto-review")
            ).primary.model.provider == "github-copilot"
            async with await owner.acquire() as new:
                assert new.generation_id != old.generation_id
                assert (
                    await plan_generation_route(new.router, "codex-auto-review")
                ).primary.model.provider == "custom"
                with pytest.raises(HTTPException) as stale:
                    await update_model_aliases(before, new.router, owner)
                assert stale.value.status_code == 409
                assert store.read().model_aliases == after.model_aliases
    finally:
        await owner.close()


def test_alias_cli_round_trip(monkeypatch):
    from typer.testing import CliRunner

    from router_maestro.cli import model
    from router_maestro.cli.main import app
    from router_maestro.config.contexts import ModelAliases

    class Client:
        current = ModelAliases(revision="a" * 64, model_aliases={})
        writes = 0

        async def model_aliases(self, update=None):
            if update is not None:
                assert self.current.revision == update.revision
                self.current = update
                self.writes += 1
            return self.current.model_copy(deep=True)

        async def list_models(self):
            return [{"provider": "custom", "id": "custom/flash", "name": "Flash"}]

    client = Client()
    monkeypatch.setattr(model, "get_admin_client", lambda: client)
    monkeypatch.setattr(model, "supports_dropdowns", lambda: True)
    monkeypatch.setattr(model, "select_dropdown", lambda prompt, choices, **kw: choices[0][1])
    runner = CliRunner()

    def invoke(*args):
        return runner.invoke(app, ["model", "alias", *args])

    assert invoke("add", "swift").exit_code == 0
    assert "custom/flash" in invoke("list").output
    assert invoke("add", "SWIFT", "custom/other").exit_code == 1
    assert invoke("set", "swift", "custom/other").exit_code == 0
    assert "custom/other" in invoke("list").output
    assert invoke("add", "my-model", "custom/flash").exit_code == 0
    assert invoke("add", "my.model", "custom/other").exit_code == 1
    assert invoke("set", "my.model", "custom/other").exit_code == 0
    assert list(client.current.model_aliases) == ["swift", "my-model"]
    assert client.current.model_aliases["my-model"] == "custom/other"
    assert invoke("remove", "MY MODEL").exit_code == 0
    assert invoke("remove", "missing").exit_code == 1
    assert invoke("remove", "SWIFT").exit_code == 0
    assert "No model aliases" in invoke("list").output
    assert client.writes == 6


async def test_context_alias_overrides_plugin_default_across_punctuation_and_case(tmp_path):
    path = tmp_path / "contexts.json"
    path.write_text(
        json.dumps(
            {
                "current": "local",
                "contexts": {
                    "local": {
                        "endpoint": "http://localhost:8080",
                        "model_aliases": {"My.Helper": "custom/gpt-4o"},
                    }
                },
            }
        )
    )
    router = _router(None)
    router._model_aliases = None
    router.alias_repository = ModelAliasRepository(path)
    router.providers["github-copilot"].model_aliases = lambda: {"my-helper": "gpt-6-luna"}  # type: ignore[method-assign]
    assert (await plan_generation_route(router, "my-helper")).primary.model.qualified_id == (
        "custom/gpt-4o"
    )


async def test_admin_errors_and_concurrent_rebuild_generation_freeze(tmp_path):
    import httpx
    from fastapi import HTTPException

    from router_maestro.cli.client import AdminClient, ServerNotRunningError
    from router_maestro.config.contexts import ModelAliases
    from router_maestro.routing.router import RouterOwner
    from router_maestro.server.routes.admin import get_model_aliases, update_model_aliases

    path = tmp_path / "contexts.json"
    store = ModelAliasRepository(path)

    def build(_snapshot):
        instance = _router()
        instance._close_lock = asyncio.Lock()
        instance._closed = False
        instance._closed_provider_ids = set()
        instance.alias_repository = store
        instance._model_aliases = None
        instance._providers_ttl = TTLCache(300)
        instance._providers_ttl.set(True)
        return instance

    owner = RouterOwner(build)
    await owner.start()
    try:
        async with await owner.acquire() as g1:
            before = await get_model_aliases(g1.router)
            await owner.rebuild()
            async with await owner.acquire() as g2:
                assert g2.generation_id != g1.generation_id
                request = ModelAliases(
                    revision=before.revision,
                    model_aliases={"codex-auto-review": "custom/gpt-4o"},
                )
                await update_model_aliases(request, g1.router, owner)
                # g2 was active at swap time even though validate_aliases ran on g1.
                assert (
                    await plan_generation_route(g2.router, "codex-auto-review")
                ).primary.model.provider == "github-copilot"

        path.write_text('{"contexts":{"local":{"endpoint":{"bad":"secret-token"}}}}')
        async with await owner.acquire() as broken:
            with pytest.raises(HTTPException) as read_err:
                await get_model_aliases(broken.router)
            assert read_err.value.status_code == 500
            assert "secret-token" not in str(read_err.value.detail)
            with pytest.raises(HTTPException) as write_err:
                await update_model_aliases(before, broken.router, owner)
            assert write_err.value.status_code == 500
            assert "secret-token" not in str(write_err.value.detail)
    finally:
        await owner.close()

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    orig_client = httpx.AsyncClient
    try:
        httpx.AsyncClient = lambda **kw: orig_client(  # type: ignore[misc,assignment]
            transport=httpx.MockTransport(refuse), **kw
        )
        with pytest.raises(ServerNotRunningError):
            await AdminClient("http://127.0.0.1:9", "sk-rm-test").model_aliases()
    finally:
        httpx.AsyncClient = orig_client  # type: ignore[misc]
