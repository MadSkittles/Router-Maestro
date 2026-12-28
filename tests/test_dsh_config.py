"""Tests for DeepSeek Harness client configuration generation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from ruamel.yaml import YAML
from typer.testing import CliRunner

from router_maestro.cli import config as cli_config
from router_maestro.cli.client import AdminClient
from router_maestro.cli.client_configs import base as cc_base
from router_maestro.cli.client_configs import get_client, list_clients
from router_maestro.cli.client_configs.base import GenerateContext, IdStyle, ModelSelection
from router_maestro.cli.client_configs.dsh import (
    DshConfig,
    _dsh_context_window,
    _dsh_reasoning_efforts,
)
from router_maestro.cli.client_configs.dsh_search import (
    DshFetchMode,
    DshSearchMode,
    configure_dsh_search,
    messages_search_models,
)
from router_maestro.cli.main import app
from router_maestro.config.priorities import SearchProviderInfo


def _astra() -> dict:
    return {
        "provider": "github-copilot",
        "id": "github-copilot/gpt-6-astra",
        "name": "GPT-6 Astra",
        "max_prompt_tokens": 872_000,
        "max_output_tokens": 128_000,
        "max_context_window_tokens": 1_000_000,
        "context_window_options": [
            {"tier": "default", "max_prompt_tokens": 872_000, "is_default": True}
        ],
        "feature_capabilities": {"vision": True},
        "reasoning_effort_values": ["low", "medium", "high", "xhigh", "max"],
    }


def _sol() -> dict:
    return {
        "provider": "github-copilot",
        "id": "github-copilot/gpt-5.6-sol-fast",
        "name": "GPT-5.6 Sol Fast (Internal only)",
        "max_prompt_tokens": 922_000,
        "max_output_tokens": 128_000,
        "max_context_window_tokens": 1_050_000,
        "context_window_options": [
            {"tier": "default", "max_prompt_tokens": 272_000, "is_default": True},
            {"tier": "long_context", "max_prompt_tokens": 922_000, "is_default": False},
        ],
        "feature_capabilities": {"vision": False},
        "reasoning_effort_values": ["none", "minimal", "low", "medium", "high", "max"],
    }


def _deepseek() -> dict:
    return {
        "provider": "deepseek",
        "id": "deepseek/deepseek-flash",
        "name": "DeepSeek-V4.1-Flash",
        "max_prompt_tokens": None,
        "max_output_tokens": 384_000,
        "max_context_window_tokens": 1_000_000,
        "context_window_options": [],
        "feature_capabilities": {"vision": True},
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
    }


def _write(
    path: Path,
    *,
    selected: dict,
    catalog: list[dict],
    source_path: Path | None = None,
) -> None:
    client = DshConfig()
    client._available_models = catalog
    selection = ModelSelection(slot="main", model=selected)
    client.write(
        level="user",
        path=path,
        models={"main": client.resolve_model_selection(selection, IdStyle.QUALIFIED)},
        ctx=GenerateContext(
            id_style=IdStyle.QUALIFIED,
            selections=(selection,),
            extras={"source_path": str(source_path or path)},
            endpoint="https://router.example",
            api_key="not-written",
        ),
    )


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return YAML(typ="safe").load(file)


def test_dsh_client_is_registered() -> None:
    assert get_client("dsh") is DshConfig
    assert [client.key for client in list_clients()] == [
        "claude-code",
        "codex",
        "antigravity",
        "dsh",
    ]


@pytest.mark.parametrize(
    ("model", "expected"),
    [(_astra(), 1_000_000), (_sol(), 1_050_000), (_deepseek(), 1_000_000)],
)
def test_dsh_context_window_uses_combined_upstream_capacity(model: dict, expected: int) -> None:
    assert _dsh_context_window(model) == expected


@pytest.mark.parametrize(
    ("allowed", "expected"),
    [
        (["low", "high"], {"low": "low", "high": "high"}),
        (
            ["high", "minimal", "low"],
            {"minimal": "minimal", "low": "low", "high": "high"},
        ),
        (["max", "high"], {"high": "high", "max": "max"}),
        (["max"], {"max": "max"}),
        (["none", "low", "high"], {"off": "none", "low": "low", "high": "high"}),
        (["none", "high"], {"off": "none", "high": "high"}),
        (["off", "low", "low", 42], {"low": "low"}),
        (["none"], False),
        ([], False),
        (["unsupported"], False),
        (None, None),
        ("low", None),
    ],
)
def test_dsh_reasoning_off_requires_catalog_support(allowed: object, expected: object) -> None:
    assert _dsh_reasoning_efforts({"reasoning_effort_values": allowed}) == expected


@pytest.mark.parametrize("model_id", ["gpt-6.1-sol", "gpt-6-astra"])
def test_dsh_omits_off_for_mandatory_reasoning_models(tmp_path: Path, model_id: str) -> None:
    path = tmp_path / "settings.yaml"
    model = {**_astra(), "id": f"github-copilot/{model_id}"}

    _write(path, selected=model, catalog=[model])

    generated = _load(path)["llm-pi-ai"]["providers"]["router-maestro"]["models"][0]
    assert generated["reasoningEfforts"] == {
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "max",
    }


def test_dsh_preserves_auto_off_none_mapping(tmp_path: Path) -> None:
    path = tmp_path / "settings.yaml"
    model = {
        **_astra(),
        "id": "router-maestro",
        "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
    }

    _write(path, selected=model, catalog=[model])

    generated = _load(path)["llm-pi-ai"]["providers"]["router-maestro"]["models"][0]
    assert generated["reasoningEfforts"]["off"] == "none"


def test_dsh_write_preserves_unrelated_settings_and_generates_catalog(tmp_path: Path) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text(
        "# keep this comment\n"
        "ui-onboarding:\n"
        "  welcomeNoticeVersion: 2026-08-13.1\n"
        "llm-pi-ai:\n"
        "  providers:\n"
        "    user-provider:\n"
        "      api: openai-responses\n"
        "    router-maestro:\n"
        "      baseURL: https://stale.invalid/v1\n"
        "permission:\n"
        "  defaultPreset: danger-full-access\n"
        "agent-default-model:\n"
        "  provider: old\n"
        "  model: old-model\n",
        encoding="utf-8",
    )

    _write(path, selected=_astra(), catalog=[_astra(), _sol()])

    text = path.read_text(encoding="utf-8")
    document = _load(path)
    assert text.startswith("# keep this comment\n")
    assert document["ui-onboarding"]["welcomeNoticeVersion"] == "2026-08-13.1"
    assert document["permission"]["defaultPreset"] == "danger-full-access"
    providers = document["llm-pi-ai"]["providers"]
    assert providers["user-provider"]["api"] == "openai-responses"
    rm = providers["router-maestro"]
    assert rm["api"] == "openai-responses"
    assert rm["baseURL"] == "https://router.example/api/openai/v1"
    assert rm["apiKeyEnv"] == "ROUTER_MAESTRO_API_KEY"
    assert "apiKey" not in rm
    assert "maxTokens" not in text
    by_id = {model["id"]: model for model in rm["models"]}
    assert by_id["github-copilot/gpt-6-astra"]["contextWindow"] == 1_000_000
    assert by_id["github-copilot/gpt-6-astra"]["input"] == ["text", "image"]
    assert "off" not in by_id["github-copilot/gpt-6-astra"]["reasoningEfforts"]
    assert by_id["github-copilot/gpt-5.6-sol-fast"]["contextWindow"] == 1_050_000
    assert by_id["github-copilot/gpt-5.6-sol-fast"]["name"] == "GPT-5.6 Sol Fast"
    assert by_id["github-copilot/gpt-5.6-sol-fast"]["input"] == ["text"]
    assert by_id["github-copilot/gpt-5.6-sol-fast"]["reasoningEfforts"] == {
        "off": "none",
        "minimal": "minimal",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "max": "max",
    }
    assert document["agent-default-model"] == {
        "provider": "router-maestro",
        "model": "github-copilot/gpt-6-astra",
    }


def test_dsh_writes_deepseek_total_context_window(tmp_path: Path) -> None:
    path = tmp_path / "settings.yaml"

    _write(path, selected=_deepseek(), catalog=[_deepseek()])

    models = _load(path)["llm-pi-ai"]["providers"]["router-maestro"]["models"]
    assert models == [
        {
            "id": "deepseek/deepseek-flash",
            "name": "DeepSeek-V4.1-Flash",
            "contextWindow": 1_000_000,
            "input": ["text", "image"],
            "reasoningEfforts": {
                "off": "none",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "xhigh",
                "max": "max",
            },
        }
    ]


def test_dsh_preview_can_read_original_target_without_modifying_it(tmp_path: Path) -> None:
    source = tmp_path / "settings.yaml"
    preview = tmp_path / "preview.yaml"
    original = "shell:\n  timeoutMs: 120000\n"
    source.write_text(original, encoding="utf-8")

    _write(preview, selected=_sol(), catalog=[_sol()], source_path=source)

    assert source.read_text(encoding="utf-8") == original
    assert _load(preview)["shell"]["timeoutMs"] == 120_000


def test_dsh_rejects_project_level_write(tmp_path: Path) -> None:
    client = DshConfig()
    selection = ModelSelection(slot="main", model=_astra())
    with pytest.raises(ValueError, match="user-level"):
        client.write(
            level="project",
            path=tmp_path / "settings.yaml",
            models={"main": "github-copilot/gpt-6-astra"},
            ctx=GenerateContext(id_style=IdStyle.QUALIFIED, selections=(selection,)),
        )


def test_dsh_cli_command_writes_user_settings(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(cc_base.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(cc_base, "_fetch_and_display_models", lambda: [_astra(), _sol()])
    monkeypatch.setattr(cc_base.Prompt, "ask", lambda *args, **kwargs: "2")
    monkeypatch.setattr(cc_base.Confirm, "ask", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        cc_base,
        "get_admin_client",
        lambda: type("AdminClient", (), {"endpoint": "https://router.example"})(),
    )

    cli_config.dsh_config(id_style=IdStyle.BARE)

    document = _load(home / ".dsh" / "settings.yaml")
    assert document["agent-default-model"] == {
        "provider": "router-maestro",
        "model": "github-copilot/gpt-5.6-sol-fast",
    }
    models = document["llm-pi-ai"]["providers"]["router-maestro"]["models"]
    assert {model["id"] for model in models} == {
        "github-copilot/gpt-6-astra",
        "github-copilot/gpt-5.6-sol-fast",
    }


def test_dsh_search_modes_use_the_home_patch_without_touching_model_settings(tmp_path, monkeypatch):
    home = tmp_path / "custom-home"
    home.mkdir()
    monkeypatch.setenv("DSH_HOME", str(home))
    path = home / "cordis.patch.yml"
    prefix = (
        "# do not rewrite\n"
        "- id: llm-pi-ai\n"
        "  config: !!js process.cwd()\n"
        "- id: agent-default-model\n"
        "  config: {provider: existing, model: current}\n"
    )
    suffix = (
        "# local plugin\n"
        "- insert:\n"
        "    - id: another-plugin\n"
        '      config: {apiKey: "local-secret"}\n'
    )
    original = (
        prefix
        + "- id: web\n  config:\n    fetchProvider: my-fetcher\n"
        + "- id: web-search-deepseek\n  config:\n    maxUses: 2  # retain\n"
        + suffix
    )
    path.write_text(original)
    client = AdminClient("https://jp.example/prefix/", "rm-secret")
    monkeypatch.setattr("router_maestro.cli.client_configs.dsh.get_admin_client", lambda: client)
    model = {
        **_deepseek(),
        "operation_capabilities": {"native_anthropic": True},
    }
    monkeypatch.setattr(client, "list_models", AsyncMock(return_value=[model]))
    monkeypatch.setattr(
        client, "get_runtime_config", AsyncMock(return_value={"web_search": "example"})
    )
    providers = [SearchProviderInfo(id="example", display_name="Example", supports_fetch=True)]
    monkeypatch.setattr(client, "list_search_providers", AsyncMock(return_value=providers))
    runner = CliRunner()
    base = ["config", "dsh", "--web-search"]
    messages = [*base, "messages", "--search-model", "deepseek/deepseek-flash"]
    preview = runner.invoke(app, [*messages, "--preview"])
    assert preview.exit_code == 0, preview.output
    assert path.read_text() == original and not list(home.glob("*.backup.*"))
    assert "local-secret" not in preview.output and "rm-secret" not in preview.output
    result = runner.invoke(app, messages)
    assert result.exit_code == 0, result.output
    text = path.read_text()
    assert text.startswith(prefix) and suffix in text and "# retain" in text
    assert "rm-secret" not in text
    assert next(home.glob("*.backup.*")).read_text() == original

    def rows():
        return {row["id"]: row["config"] for row in YAML(typ="rt").load(path) if "id" in row}

    assert rows()["web"] == {"searchProvider": "deepseek-official", "fetchProvider": "my-fetcher"}
    assert rows()["web-search-deepseek"] == {
        "maxUses": 2,
        "baseURL": "https://jp.example/prefix/api/anthropic/v1",
        "apiKeyEnv": "ROUTER_MAESTRO_API_KEY",
        "model": "deepseek/deepseek-flash",
    }
    standalone = [*base, "standalone", "--web-fetch", "provider"]
    for _ in range(2):
        result = runner.invoke(app, standalone)
        assert result.exit_code == 0, result.output
    assert len(list(home.glob("*.backup.*"))) == 2
    assert path.read_text().count("- id: web\n") == 1 and suffix in path.read_text()
    assert rows()["web"] == {
        "searchProvider": "deepseek-search-api",
        "fetchProvider": "deepseek-fetch-api",
    }
    assert rows()["web-deepseek-api"] == {
        "searchBaseURL": "https://jp.example/prefix/api/anthropic/v1/tools",
        "searchApiKeyEnv": "ROUTER_MAESTRO_API_KEY",
        "fetchBaseURL": "https://jp.example/prefix/api/anthropic/v1/tools",
        "fetchApiKeyEnv": "ROUTER_MAESTRO_API_KEY",
        "sendOriginalQuestion": False,
    }
    assert not (home / "settings.yaml").exists()
    assert not (home / "profiles").exists()
    result = runner.invoke(app, [*messages, "--web-fetch", "http"])
    assert result.exit_code == 0 and rows()["web"]["fetchProvider"] == "http"


@pytest.mark.parametrize("initial", ["", "# global\n", "# global\n[]\n", "- id: existing\n"])
def test_new_dsh_search_config_is_idempotent_and_local_fetch_is_preserved(tmp_path, initial):
    target = tmp_path / "cordis.patch.yml"
    if initial:
        target.write_text(initial)
    args = {"endpoint": "http://localhost:8080/", "mode": DshSearchMode.STANDALONE}
    preview = configure_dsh_search(target, **args)
    assert target.exists() == bool(initial)
    first = configure_dsh_search(target, **args, apply=True)
    assert first.preview == preview.preview
    saved = target.read_text()
    assert "fetchProvider: http" in saved and "searchProvider: deepseek-search-api" in saved
    if initial.startswith("#"):
        assert saved.startswith("# global")
    second = configure_dsh_search(target, **args, apply=True)
    assert second.backup is None and target.read_text() == saved


@pytest.mark.parametrize(
    "bad",
    [
        "settings: {mode: wrong-file}",
        "- id: web\n  config: [invalid",
        "- id: web\n- id: web\n",
        "- id: web\n  config: !!js process.env.PRIVATE\n",
        "- id: web-search-deepseek\n  config: {apiKey: PRIVATE}\n",
        "- id: web-search-deepseek\n  disabled: true\n",
    ],
)
def test_invalid_or_unsafe_dsh_patch_remains_intact(tmp_path, bad):
    target = tmp_path / "cordis.patch.yml"
    target.write_text(bad)
    with pytest.raises(ValueError) as error:
        configure_dsh_search(
            target,
            endpoint="https://jp.example",
            mode=DshSearchMode.MESSAGES,
            model="provider/flash",
            fetch=DshFetchMode.HTTP,
            apply=True,
        )
    assert "PRIVATE" not in str(error.value)
    assert target.read_text() == bad and not list(tmp_path.glob("*.backup.*"))


@pytest.mark.parametrize(
    ("bad", "mode", "fetch"),
    [
        (
            "- id: web-deepseek-api\n  config: {searchApiKey: PRIVATE}\n",
            DshSearchMode.STANDALONE,
            DshFetchMode.KEEP,
        ),
        (
            "- id: web-deepseek-api\n  config: {fetchApiKey: PRIVATE}\n",
            DshSearchMode.MESSAGES,
            DshFetchMode.PROVIDER,
        ),
        (
            "- id: web-deepseek-api\n  config: {apiKey: PRIVATE}\n",
            DshSearchMode.STANDALONE,
            DshFetchMode.KEEP,
        ),
    ],
)
def test_inline_web_deepseek_api_keys_block_redirection(tmp_path, bad, mode, fetch):
    target = tmp_path / "cordis.patch.yml"
    target.write_text(bad)
    with pytest.raises(ValueError, match="inline DSH search key") as error:
        configure_dsh_search(
            target,
            endpoint="https://jp.example",
            mode=mode,
            model="provider/flash" if mode == DshSearchMode.MESSAGES else None,
            fetch=fetch,
            apply=True,
        )
    assert "PRIVATE" not in str(error.value)
    assert target.read_text() == bad and not list(tmp_path.glob("*.backup.*"))


def test_dsh_cli_rejects_id_style_with_web_search():
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["config", "dsh", "--web-search", "standalone", "--id-style", "bare"],
        env={"NO_COLOR": "1"},
    )
    assert result.exit_code != 0
    assert "legacy model catalog" in result.output


def test_dsh_messages_model_selection_is_capability_based():
    legacy = {**_deepseek(), "operation_capabilities": {"native_anthropic": True}}
    explicit = {
        "provider": "demo",
        "id": "custom",
        "operation_capabilities": {"native_anthropic": True},
        "feature_capabilities": {"messages_web_search": True},
    }
    unsupported = {**explicit, "feature_capabilities": {"messages_web_search": False}}
    assert messages_search_models([_sol(), legacy, explicit]) == ["demo/custom"]
    assert messages_search_models([_sol(), legacy]) == [legacy["id"]]
    assert not messages_search_models([unsupported, {**explicit, "virtual": True}])


@pytest.mark.asyncio
async def test_builtin_provider_catalogs_advertise_messages_web_search_accurately(monkeypatch):
    import httpx

    from router_maestro.providers.anthropic import AnthropicProvider
    from router_maestro.providers.copilot import CopilotProvider

    anthropic_models = [
        {
            "provider": m.provider,
            "id": m.id,
            "operation_capabilities": dict(m.operation_capabilities),
            "feature_capabilities": dict(m.feature_capabilities),
        }
        for m in await AnthropicProvider().list_models()
    ]
    assert messages_search_models(anthropic_models) == [
        "anthropic/claude-sonnet-4-20250514",
        "anthropic/claude-3-5-sonnet-20241022",
        "anthropic/claude-3-5-haiku-20241022",
    ]

    copilot = CopilotProvider()
    copilot._cached_token = "tok"
    monkeypatch.setattr(copilot, "ensure_token", AsyncMock(return_value="tok"))

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "claude-sonnet-4.6",
                        "name": "Claude Sonnet 4.6",
                        "model_picker_enabled": True,
                        "supported_endpoints": ["/chat/completions", "/v1/messages"],
                        "capabilities": {"type": "chat", "supports": {"tool_calls": True}},
                    }
                ]
            },
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("httpx.AsyncClient", lambda *args, **kwargs: mock_client)
    copilot_models = [
        {
            "provider": m.provider,
            "id": m.id,
            "operation_capabilities": {str(k): v for k, v in m.operation_capabilities.items()},
            "feature_capabilities": {str(k): v for k, v in m.feature_capabilities.items()},
        }
        for m in await copilot.list_models(force_refresh=True)
    ]
    assert copilot_models[0]["feature_capabilities"]["messages_web_search"] is False
    assert messages_search_models(copilot_models) == []
