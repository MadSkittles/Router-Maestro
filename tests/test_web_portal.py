"""Tests for the loopback-only Router-Maestro web portal."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Literal

import httpx
import pytest
from fastapi.testclient import TestClient

from router_maestro.cli.client_configs.antigravity import ShellKind
from router_maestro.cli.client_configs.base import ContextWindowChoice
from router_maestro.config.contexts import ContextConfig, ContextsConfig
from router_maestro.web.app import create_portal_app
from router_maestro.web.service import (
    PortalAutoConfigRequest,
    PortalConfigRequest,
    PortalService,
    PortalServiceError,
)


def _contexts() -> ContextsConfig:
    return ContextsConfig(
        current="hk",
        contexts={
            "hk": ContextConfig(
                endpoint="https://router.example",
                api_key="sk-rm-secret",
            )
        },
    )


def _catalog() -> dict:
    return {
        "models": [
            {
                "provider": "github-copilot",
                "id": "github-copilot/gpt-5.6-sol",
                "name": "GPT-5.6 Sol",
                "context_window_options": [
                    {
                        "tier": "default",
                        "max_prompt_tokens": 272_000,
                        "is_default": True,
                    },
                    {
                        "tier": "long_context",
                        "max_prompt_tokens": 1_000_000,
                        "is_default": False,
                    },
                ],
                "operation_capabilities": {
                    "responses": True,
                    "chat": True,
                },
            },
            {
                "provider": "openai",
                "id": "openai/gpt-5.6-sol",
                "name": "GPT-5.6 Sol",
                "context_window_options": [
                    {
                        "tier": "default",
                        "max_prompt_tokens": 272_000,
                        "is_default": True,
                    }
                ],
                "operation_capabilities": {"responses": True},
            },
            {
                "provider": "github-copilot",
                "id": "github-copilot/gpt-5.6-sol-fast",
                "name": "GPT-5.6 Sol Fast (internal only)",
                "context_window_options": [
                    {
                        "tier": "default",
                        "max_prompt_tokens": 272_000,
                        "is_default": True,
                    }
                ],
                "operation_capabilities": {"responses": True},
            },
        ]
    }


def _stub_bundled_codex_catalog() -> dict:
    return {
        "models": [
            {
                "slug": "gpt-5.6-terra",
                "display_name": "GPT-5.6 Terra",
                "description": "Bundled baseline",
                "context_window": 400_000,
                "max_context_window": 1_050_000,
            }
        ]
    }


def _transport(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/health":
        return httpx.Response(200, json={"status": "healthy"})
    if request.url.path == "/api/admin/models":
        assert request.headers["Authorization"] == "Bearer sk-rm-secret"
        return httpx.Response(200, json=_catalog())
    if request.url.path == "/api/admin/priorities":
        config = {
            "revision": "a" * 64,
            "priorities": [],
            "fallback": {"strategy": "priority", "maxRetries": 2},
            "model_overrides": {},
            "thinking": {"default_budget": 16000, "auto_enable": False, "model_budgets": {}},
            "guards": {
                "leak_guard": {"enabled": True},
                "runaway_guard": {"enabled": True, "max_bytes": 10000000, "max_deltas": 50000},
            },
            "beta_strip": [],
            "audit": {"enabled": False, "trace_dir": None},
            "auto": {
                "mode": "task-router",
                "capability_policy": "strict",
                "priority_chain": [],
                "task_router": {
                    "router_model": "github-copilot/gpt-5.6-sol",
                    "task_models": {
                        task: "github-copilot/gpt-5.6-sol"
                        for task in ("fast", "general", "coding", "deep_reasoning")
                    },
                },
            },
        }
        if request.method == "PATCH":
            body = json.loads(request.content)
            config.update(body)
            config["revision"] = "b" * 64
        return httpx.Response(200, json=config)
    return httpx.Response(404)


def _service(tmp_path: Path, **overrides) -> PortalService:
    defaults = {
        "contexts_loader": _contexts,
        "home": tmp_path / "home",
        "projects_file": tmp_path / "router-maestro" / "projects.json",
        "environment": {},
        "transport": httpx.MockTransport(_transport),
    }
    defaults.update(overrides)
    return PortalService(**defaults)


def test_context_list_redacts_keys(tmp_path: Path) -> None:
    service = _service(tmp_path)

    contexts = service.list_contexts()
    assert contexts[0].model_dump() == {
        "name": "hk",
        "endpoint": "https://router.example",
        "current": True,
        "has_api_key": True,
    }


def test_model_display_names_use_consistent_product_casing() -> None:
    assert PortalService._model_name({"name": "gpt-5.6-sol", "id": "gpt-5.6-sol"}) == (
        "GPT-5.6 Sol"
    )
    internal = {
        "name": "GPT-5.6 Sol Fast (internal only)",
        "id": "gpt-5.6-sol-fast",
    }
    assert PortalService._model_name(internal) == "GPT-5.6 Sol Fast"
    assert PortalService._is_internal_model(internal) is True
    assert PortalService._is_internal_model({"name": "Internal Affairs"}) is False


def test_virtual_auto_model_uses_aggregate_transport_capability_summary() -> None:
    assert PortalService._transport_names(
        {
            "virtual": True,
            "operation_capabilities": {"responses": True},
        }
    ) == ["Responses", "Chat", "Messages"]
    assert PortalService._transport_names(
        {
            "virtual": False,
            "operation_capabilities": {"responses": True},
        }
    ) == ["Responses"]
    assert (
        PortalService._model_name({"name": "MAI-Code-1.1-Flash", "id": "mai-code-1.1-flash"})
        == "MAI Code 1.1 Flash"
    )


@pytest.mark.asyncio
async def test_health_and_models_are_context_scoped(tmp_path: Path) -> None:
    ticks = [10.0, 10.041]

    def clock() -> float:
        return ticks.pop(0) if ticks else 20.0

    service = _service(tmp_path, clock=clock)

    health = await service.health("hk")
    catalog = await service.list_models("hk")

    assert health.healthy is True
    assert health.latency_ms == 41
    assert catalog.requires_claude_role_mappings is True
    assert [model.key for model in catalog.models] == [
        "github-copilot/gpt-5.6-sol",
        "openai/gpt-5.6-sol",
        "github-copilot/gpt-5.6-sol-fast",
    ]
    assert catalog.models[0].provider_name == "GitHub Copilot"
    assert catalog.models[0].context_label == "272K / 1M"
    assert catalog.models[0].transports == ["Responses", "Chat"]
    assert catalog.models[2].name == "GPT-5.6 Sol Fast"
    assert catalog.models[2].internal is True


@pytest.mark.asyncio
async def test_claude_opus_55_872k_context_is_projected_and_written_as_one_million(
    tmp_path: Path,
) -> None:
    model = {
        "provider": "github-copilot",
        "id": "github-copilot/claude-opus-5.5",
        "name": "Claude Opus 5.5",
        "max_output_tokens": 128_000,
        "max_context_window_tokens": 1_000_000,
        "context_window_options": [
            {
                "tier": "default",
                "max_prompt_tokens": 200_000,
                "is_default": False,
            },
            {
                "tier": "long_context",
                "max_prompt_tokens": 872_000,
                "is_default": True,
            },
        ],
        "operation_capabilities": {"native_anthropic": True},
    }

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/admin/models":
            return httpx.Response(200, json={"models": [model]})
        return httpx.Response(404)

    service = _service(tmp_path, transport=httpx.MockTransport(transport))
    catalog = await service.list_models("hk")
    result = await service.preview_config(
        PortalConfigRequest(
            context="hk",
            client="claude-code",
            main_model="github-copilot/claude-opus-5.5",
            context_window=ContextWindowChoice.CONTEXT_1M,
        )
    )

    assert [window.claude_code_1m for window in catalog.models[0].context_windows] == [
        False,
        True,
    ]
    assert catalog.models[0].context_windows[1].label == "872K"
    assert '"ANTHROPIC_MODEL": "github-copilot/claude-opus-5.5[1m]"' in result.content
    assert '"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "1000000"' in result.content


@pytest.mark.asyncio
async def test_auto_config_round_trips_through_selected_context(tmp_path: Path) -> None:
    service = _service(tmp_path)
    current = await service.get_auto_config("hk")

    updated = await service.update_auto_config(
        "hk",
        PortalAutoConfigRequest(
            revision=current["revision"],
            mode="priority-chain",
            capability_policy="strict",
            priority_chain=["github-copilot/gpt-5.6-sol"],
            router_model="github-copilot/gpt-5.6-sol",
            task_models=current["auto"]["task_router"]["task_models"],
        ),
    )

    assert updated["revision"] == "b" * 64
    assert updated["auto"]["mode"] == "priority-chain"
    assert updated["auto"]["priority_chain"] == ["github-copilot/gpt-5.6-sol"]


def test_project_registry_merges_client_trust_and_explicit_paths(tmp_path: Path) -> None:
    home = tmp_path / "home"
    shared = tmp_path / "shared"
    codex_only = tmp_path / "codex-only"
    antigravity_project = tmp_path / "antigravity-project"
    gemini_parent = tmp_path / "gemini-workspaces"
    gemini_project = gemini_parent / "gemini-project"
    added = tmp_path / "added"
    for path in (shared, codex_only, antigravity_project, gemini_project, added):
        path.mkdir(parents=True)
        (path / ".git").mkdir()

    home.mkdir()
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "projects": {
                    str(shared): {"hasTrustDialogAccepted": True},
                    str(tmp_path / "ignored"): {"hasTrustDialogAccepted": False},
                }
            }
        ),
        encoding="utf-8",
    )
    (home / ".codex").mkdir()
    (home / ".codex" / "config.toml").write_text(
        (
            f'[projects."{shared}"]\ntrust_level = "trusted"\n\n'
            f'[projects."{codex_only}"]\ntrust_level = "trusted"\n'
        ),
        encoding="utf-8",
    )
    (home / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps({"trustedWorkspaces": [str(antigravity_project)]}),
        encoding="utf-8",
    )
    (home / ".gemini" / "trustedFolders.json").write_text(
        f'{{\n  // Gemini CLI accepts JSONC comments\n  "{gemini_project}": "TRUST_PARENT"\n}}\n',
        encoding="utf-8",
    )
    projects_file = tmp_path / "config" / "projects.json"
    projects_file.parent.mkdir()
    projects_file.write_text(json.dumps({"projects": [str(added)]}), encoding="utf-8")

    service = PortalService(
        contexts_loader=_contexts,
        home=home,
        projects_file=projects_file,
        environment={},
    )
    projects = {project.path: project.sources for project in service.list_projects()}

    assert projects[str(shared.resolve())] == ["Claude", "Codex"]
    assert projects[str(codex_only.resolve())] == ["Codex"]
    assert projects[str(antigravity_project.resolve())] == ["Antigravity"]
    assert projects[str(gemini_project.resolve())] == ["Gemini"]
    assert projects[str(added.resolve())] == ["Added"]


def test_add_project_persists_without_modifying_client_trust(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    service = _service(tmp_path)

    added = service.add_project(str(project))

    assert added.path == str(project.resolve())
    assert "Added" in added.sources
    assert json.loads(service.projects_file.read_text(encoding="utf-8")) == {
        "projects": [str(project.resolve())]
    }


def _claude_request(
    level: Literal["user", "project"] = "user",
    project_path: str | None = None,
) -> PortalConfigRequest:
    roles = {
        role: "github-copilot/gpt-5.6-sol"
        for role in ("fable", "opus", "sonnet", "haiku", "subagent")
    }
    return PortalConfigRequest(
        context="hk",
        client="claude-code",
        level=level,
        project_path=project_path,
        main_model="github-copilot/gpt-5.6-sol",
        context_window=ContextWindowChoice.CONTEXT_1M,
        role_models=roles,
        keep_provider_prefix=True,
    )


@pytest.mark.asyncio
async def test_preview_uses_selected_context_and_redacts_api_key(tmp_path: Path) -> None:
    service = _service(tmp_path)

    result = await service.preview_config(_claude_request())

    assert result.target_path == str(service.home / ".claude" / "settings.json")
    assert not Path(result.target_path).exists()
    assert '"ANTHROPIC_AUTH_TOKEN": "********"' in result.content
    assert "sk-rm-secret" not in result.content
    assert '"ANTHROPIC_BASE_URL": "https://router.example/api/anthropic"' in result.content
    assert '"ANTHROPIC_MODEL": "github-copilot/gpt-5.6-sol[1m]"' in result.content


@pytest.mark.asyncio
async def test_apply_backs_up_and_preserves_unmanaged_claude_settings(tmp_path: Path) -> None:
    service = _service(tmp_path)
    target = service.home / ".claude" / "settings.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps(
            {
                "permissions": {"allow": ["Read"]},
                "env": {"CUSTOM_VALUE": "keep", "ANTHROPIC_AUTH_TOKEN": "old"},
            }
        ),
        encoding="utf-8",
    )

    result = await service.apply_config(_claude_request())
    written = json.loads(target.read_text(encoding="utf-8"))

    assert result.backup_path is not None
    assert Path(result.backup_path).exists()
    assert written["permissions"] == {"allow": ["Read"]}
    assert written["env"]["CUSTOM_VALUE"] == "keep"
    assert written["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-rm-secret"
    assert "sk-rm-secret" not in result.content


@pytest.mark.asyncio
async def test_codex_preview_does_not_require_running_codex_binary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called():
        raise AssertionError("preview must not inspect the installed Codex catalog")

    monkeypatch.setattr(
        "router_maestro.cli.client_configs.codex._load_bundled_codex_catalog",
        fail_if_called,
    )
    service = _service(tmp_path)
    request = PortalConfigRequest(
        context="hk",
        client="codex",
        main_model="openai/gpt-5.6-sol",
    )

    result = await service.preview_config(request)

    assert 'model = "openai/gpt-5.6-sol"' in result.content
    assert 'base_url = "https://router.example/api/openai/v1"' in result.content
    assert str(service.home / ".codex" / "router-maestro-models.json") in result.content
    assert result.model_catalog_path == str(service.home / ".codex" / "router-maestro-models.json")
    assert result.model_catalog_updated is False
    assert not (service.home / ".codex" / "router-maestro-models.json").exists()


@pytest.mark.asyncio
async def test_codex_apply_refreshes_user_model_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "router_maestro.cli.client_configs.codex._load_bundled_codex_catalog",
        lambda: _stub_bundled_codex_catalog(),
    )
    service = _service(tmp_path)
    service._model_cache["hk"] = (
        service._clock(),
        [{"provider": "stale", "id": "stale/model", "name": "Stale Model"}],
    )
    request = PortalConfigRequest(
        context="hk",
        client="codex",
        main_model="openai/gpt-5.6-sol",
    )

    result = await service.apply_config(request)

    catalog_path = service.home / ".codex" / "router-maestro-models.json"
    assert result.model_catalog_path == str(catalog_path)
    assert result.model_catalog_updated is True
    assert catalog_path.exists()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert "openai/gpt-5.6-sol" in {model["slug"] for model in catalog["models"]}


@pytest.mark.asyncio
async def test_codex_apply_can_skip_existing_model_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called():
        raise AssertionError("skipped update must not inspect the Codex catalog")

    monkeypatch.setattr(
        "router_maestro.cli.client_configs.codex._load_bundled_codex_catalog",
        fail_if_called,
    )
    service = _service(tmp_path)
    catalog_path = service.home / ".codex" / "router-maestro-models.json"
    catalog_path.parent.mkdir(parents=True)
    catalog_path.write_text('{"sentinel": true}\n', encoding="utf-8")
    request = PortalConfigRequest(
        context="hk",
        client="codex",
        main_model="openai/gpt-5.6-sol",
        update_model_catalog=False,
    )

    result = await service.apply_config(request)

    assert result.model_catalog_path is None
    assert result.model_catalog_updated is False
    assert json.loads(catalog_path.read_text(encoding="utf-8")) == {"sentinel": True}


@pytest.mark.asyncio
async def test_codex_apply_reports_catalog_generation_failure_without_broken_pointer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "router_maestro.cli.client_configs.codex._load_bundled_codex_catalog",
        lambda: None,
    )
    service = _service(tmp_path)
    request = PortalConfigRequest(
        context="hk",
        client="codex",
        main_model="openai/gpt-5.6-sol",
    )

    result = await service.apply_config(request)

    assert result.model_catalog_updated is False
    assert result.model_catalog_error is not None
    assert "model_catalog_json" not in result.content
    assert not (service.home / ".codex" / "router-maestro-models.json").exists()


@pytest.mark.asyncio
async def test_codex_project_apply_refreshes_and_points_to_shared_user_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "router_maestro.cli.client_configs.codex._load_bundled_codex_catalog",
        lambda: _stub_bundled_codex_catalog(),
    )
    service = _service(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    service.add_project(str(project))
    user_config = service.home / ".codex" / "config.toml"
    user_config.parent.mkdir(parents=True)
    user_config.write_text(
        'model_provider = "router-maestro-hk"\n\n'
        "[model_providers.router-maestro-hk]\n"
        'base_url = "https://router.example/api/openai/v1"\n',
        encoding="utf-8",
    )
    request = PortalConfigRequest(
        context="hk",
        client="codex",
        level="project",
        project_path=str(project),
        main_model="openai/gpt-5.6-sol",
    )

    result = await service.apply_config(request)

    catalog_path = service.home / ".codex" / "router-maestro-models.json"
    assert result.model_catalog_updated is True
    assert result.model_catalog_path == str(catalog_path)
    assert catalog_path.exists()
    with open(project / ".codex" / "config.toml", "rb") as file:
        project_config = tomllib.load(file)
    assert project_config["model_catalog_json"] == str(catalog_path)


@pytest.mark.asyncio
async def test_codex_project_requires_matching_user_level_context(tmp_path: Path) -> None:
    service = _service(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    service.add_project(str(project))
    request = PortalConfigRequest(
        context="hk",
        client="codex",
        level="project",
        project_path=str(project),
        main_model="openai/gpt-5.6-sol",
    )

    with pytest.raises(PortalServiceError, match="user-level Router-Maestro provider"):
        await service.preview_config(request)

    user_config = service.home / ".codex" / "config.toml"
    user_config.parent.mkdir(parents=True)
    user_config.write_text(
        'model_provider = "router-maestro-hk"\n\n'
        "[model_providers.router-maestro-hk]\n"
        'base_url = "https://router.example/api/openai/beta/v1"\n',
        encoding="utf-8",
    )

    result = await service.preview_config(request)
    assert result.target_path == str(project / ".codex" / "config.toml")
    assert 'model = "openai/gpt-5.6-sol"' in result.content
    assert (
        f'model_catalog_json = "{service.home / ".codex" / "router-maestro-models.json"}"'
        in result.content
    )


@pytest.mark.asyncio
async def test_codex_project_mismatch_explains_model_override_boundary(tmp_path: Path) -> None:
    contexts = ContextsConfig(
        current="hk",
        contexts={
            "hk": ContextConfig(endpoint="https://router.example", api_key="sk-rm-secret"),
            "jp": ContextConfig(endpoint="https://router-jp.example", api_key="sk-rm-jp"),
        },
    )
    service = _service(tmp_path, contexts_loader=lambda: contexts)
    project = tmp_path / "project"
    project.mkdir()
    service.add_project(str(project))
    user_config = service.home / ".codex" / "config.toml"
    user_config.parent.mkdir(parents=True)
    user_config.write_text(
        'model_provider = "router-maestro-jp"\n\n'
        "[model_providers.router-maestro-jp]\n"
        'base_url = "https://router-jp.example/api/openai/v1"\n',
        encoding="utf-8",
    )
    request = PortalConfigRequest(
        context="hk",
        client="codex",
        level="project",
        project_path=str(project),
        main_model="openai/gpt-5.6-sol",
    )

    with pytest.raises(PortalServiceError) as error:
        await service.preview_config(request)

    assert "can override model" in error.value.detail
    assert "context 'jp'" in error.value.detail


@pytest.mark.asyncio
async def test_antigravity_portal_displays_env_vars_only_without_modifying_files(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def fail_on_catalog(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(500)

    service = _service(
        tmp_path,
        environment={"SHELL": "/bin/zsh"},
        transport=httpx.MockTransport(fail_on_catalog),
    )

    preview = await service.preview_config(PortalConfigRequest(context="hk", client="antigravity"))
    assert calls == []
    assert preview.shell == "zsh"
    assert preview.target_path == "~/.zshrc"
    assert 'export GOOGLE_GEMINI_BASE_URL="https://router.example/api/gemini"' in preview.content
    assert 'export GEMINI_API_KEY="********"' in preview.content
    assert "sk-rm-secret" not in preview.content
    assert not (service.home / ".zshrc").exists()
    assert not (service.home / ".gemini").exists()

    fish = await service.preview_config(
        PortalConfigRequest(context="hk", client="antigravity", shell=ShellKind.FISH)
    )
    assert fish.shell == "fish"
    assert 'set -gx GOOGLE_GEMINI_BASE_URL "https://router.example/api/gemini"' in fish.content
    assert 'set -gx GEMINI_API_KEY "********"' in fish.content

    powershell = await service.preview_config(
        PortalConfigRequest(context="hk", client="antigravity", shell=ShellKind.POWERSHELL)
    )
    assert powershell.shell == "powershell"
    assert "$env:GOOGLE_GEMINI_BASE_URL = 'https://router.example/api/gemini'" in powershell.content
    assert "$env:GEMINI_API_KEY = '********'" in powershell.content

    with pytest.raises(PortalServiceError, match="display-only") as apply_err:
        await service.apply_config(PortalConfigRequest(context="hk", client="antigravity"))
    assert apply_err.value.status_code == 400
    assert not (service.home / ".zshrc").exists()
    assert not (service.home / ".gemini").exists()


@pytest.mark.asyncio
async def test_antigravity_project_scope_and_removed_gemini_client_are_rejected(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path, environment={"SHELL": "/bin/zsh"})
    project = tmp_path / "project"
    project.mkdir()
    service.add_project(str(project))
    project_request = PortalConfigRequest(
        context="hk",
        client="antigravity",
        level="project",
        project_path=str(project),
    )
    with pytest.raises(PortalServiceError, match="user-level"):
        await service.preview_config(project_request)

    with TestClient(create_portal_app(service)) as client:
        removed = client.post(
            "/api/config/preview",
            json={"context": "hk", "client": "gemini", "main_model": "github-copilot/gpt-5.6-sol"},
        )
        assert removed.status_code == 422
        ok = client.post("/api/config/preview", json={"context": "hk", "client": "antigravity"})
        assert ok.status_code == 200
        assert ok.json()["shell"] == "zsh"
        assert "sk-rm-secret" not in ok.text
        apply_resp = client.post(
            "/api/config/apply", json={"context": "hk", "client": "antigravity"}
        )
        assert apply_resp.status_code == 400


@pytest.mark.asyncio
async def test_dsh_preview_preserves_existing_settings_and_uses_total_context(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    target = service.home / ".dsh" / "settings.yaml"
    target.parent.mkdir(parents=True)
    target.write_text(
        "# retained\n"
        "permission:\n"
        "  defaultPreset: danger-full-access\n"
        "llm-pi-ai:\n"
        "  providers:\n"
        "    private-provider:\n"
        "      apiKey: sk-private-inline\n"
        "      headers:\n"
        "        Authorization: Bearer private-header\n",
        encoding="utf-8",
    )
    request = PortalConfigRequest(
        context="hk",
        client="dsh",
        main_model="github-copilot/gpt-5.6-sol",
        keep_provider_prefix=False,
    )

    result = await service.preview_config(request)

    assert result.target_path == str(target)
    assert target.read_text(encoding="utf-8").startswith("# retained\n")
    assert "# retained" in result.content
    assert "defaultPreset: danger-full-access" in result.content
    assert "api: openai-responses" in result.content
    assert "baseURL: https://router.example/api/openai/v1" in result.content
    assert "apiKeyEnv: ROUTER_MAESTRO_API_KEY" in result.content
    assert "sk-private-inline" not in result.content
    assert "private-header" not in result.content
    assert result.content.count("********") == 2
    # DSH always keeps provider-qualified routes even when the generic portal
    # switch is false.
    assert "model: github-copilot/gpt-5.6-sol" in result.content


@pytest.mark.asyncio
async def test_dsh_apply_generates_full_catalog_with_combined_context_windows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    service = _service(tmp_path)
    catalog = _catalog()
    catalog["models"][0].update(
        {
            "max_prompt_tokens": 922_000,
            "max_output_tokens": 128_000,
            "max_context_window_tokens": 1_050_000,
            "feature_capabilities": {"vision": True},
            "reasoning_effort_values": ["low", "medium", "high", "max"],
        }
    )

    async def load_models(*args, **kwargs):
        del args, kwargs
        return catalog["models"]

    monkeypatch.setattr(service, "_load_raw_models", load_models)
    request = PortalConfigRequest(
        context="hk",
        client="dsh",
        main_model="github-copilot/gpt-5.6-sol",
    )

    result = await service.apply_config(request)

    assert result.backup_path is None
    assert "contextWindow: 1050000" in result.content
    assert "- image" in result.content
    assert (service.home / ".dsh" / "settings.yaml").exists()


@pytest.mark.asyncio
async def test_dsh_project_scope_is_rejected(tmp_path: Path) -> None:
    service = _service(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    service.add_project(str(project))
    request = PortalConfigRequest(
        context="hk",
        client="dsh",
        level="project",
        project_path=str(project),
        main_model="github-copilot/gpt-5.6-sol",
    )

    with pytest.raises(PortalServiceError, match="user-level"):
        await service.preview_config(request)


def test_portal_app_serves_ui_and_sensitive_key_only_on_explicit_route(tmp_path: Path) -> None:
    app = create_portal_app(_service(tmp_path))

    with TestClient(app) as client:
        page = client.get("/")
        favicon = client.get("/favicon.svg")
        meta = client.get("/api/meta")
        contexts = client.get("/api/contexts")
        key = client.get("/api/contexts/hk/key")

    assert page.status_code == 200
    assert "ROUTER-MAESTRO" in page.text
    assert "Codex Catalog" in page.text
    assert '<option value="antigravity">Antigravity CLI</option>' in page.text
    assert '<option value="gemini">' not in page.text
    assert 'antigravity: "Shell environment (display only)"' in page.text
    assert 'id="rm-antigravity-shell"' in page.text
    assert 'id="rm-antigravity-help"' in page.text
    assert "COPY ENV" in page.text
    assert '<option value="dsh">DeepSeek Harness</option>' in page.text
    assert 'dsh: "~/.dsh/settings.yaml"' in page.text
    assert "SAVE AUTO PROFILE" in page.text
    assert "Task routing and fallback settings" in page.text
    assert "Exclude unknown models" in page.text
    assert "Smart Auto only" in page.text
    assert 'id="rm-auto-chain-list"' in page.text
    assert 'id="rm-auto-chain-add"' in page.text
    assert 'id="rm-auto-router-model-meta"' in page.text
    assert 'data-auto-task-meta="fast"' in page.text
    assert 'data-auto-task-meta="deep_reasoning"' in page.text
    assert 'className = "rm-auto-chain-choice"' in page.text
    assert "+ ADD FALLBACK" in page.text
    assert 'id="rm-auto-chain"' not in page.text
    assert 'option.textContent = model.name + " // " + model.provider_name' not in page.text
    assert "option.textContent = model.name;" in page.text
    assert 'model.virtual ? " rm-model-row--auto" : ""' in page.text
    assert 'model.virtual ? " rm-model-name--auto" : ""' in page.text
    assert 'internalBadge.textContent = "INTERNAL"' in page.text
    assert 'internalBadge.className = "rm-model-badge--internal"' in page.text
    assert "@keyframes rm-auto-name-flow" in page.text
    assert "@keyframes rm-auto-row-flow" in page.text
    assert "grid-template-rows 760ms" in page.text
    assert "transition-duration: 520ms" in page.text
    assert ".rm-auto-editor.is-open:not(.is-revealing)" in page.text
    assert "> .rm-auto-editor-content" in page.text
    assert "overflow: visible" in page.text
    assert "@keyframes rm-auto-editor-pulse" in page.text
    assert "@keyframes rm-auto-editor-flare" in page.text
    assert 'autoRouting.classList.add("is-open", "is-revealing")' in page.text
    assert 'autoRouting.classList.add("is-collapsing")' in page.text
    assert 'autoRouting.addEventListener("transitionend"' in page.text
    assert 'event.propertyName !== "grid-template-rows"' in page.text
    assert "function setAutoRoutingVisible(visible)" in page.text
    assert "function syncAutoRouting()" in page.text
    assert 'autoRouting.addEventListener("animationend"' in page.text
    assert 'window.matchMedia("(prefers-reduced-motion: reduce)")' in page.text
    assert "targetPath.textContent = result.target_path" not in page.text
    assert 'windowOption.claude_code_1m ? " extended" : " standard"' in page.text
    assert 'option.dataset.context = windowOption.claude_code_1m ? "1m" : "default"' in page.text
    assert 'return option.dataset.context || "default"' in page.text
    assert "windowOption.max_prompt_tokens > 900000" not in page.text
    assert "@media (prefers-reduced-motion: reduce)" in page.text
    assert "rm-catalog-toggle" in page.text
    assert '<link rel="icon" href="/favicon.svg" type="image/svg+xml">' in page.text
    assert favicon.status_code == 200
    assert favicon.headers["content-type"].startswith("image/svg+xml")
    assert "Router-Maestro Route-M" in favicon.text
    assert "LOOPBACK ONLY" in page.text
    assert page.headers["X-Frame-Options"] == "DENY"
    assert meta.json()["version"]
    assert contexts.json() == [
        {
            "name": "hk",
            "endpoint": "https://router.example",
            "current": True,
            "has_api_key": True,
        }
    ]
    assert "sk-rm-secret" not in contexts.text
    assert key.json() == {"api_key": "sk-rm-secret"}
    assert key.headers["Cache-Control"] == "no-store"


def test_portal_rejects_non_loopback_host_header(tmp_path: Path) -> None:
    app = create_portal_app(_service(tmp_path))
    with TestClient(app) as client:
        response = client.get("/", headers={"Host": "attacker.example"})
    assert response.status_code == 400


def test_portal_edits_only_selected_server_aliases_and_reports_conflicts(tmp_path):
    snapshot = {"revision": "a" * 64, "model_aliases": {"flash": "custom/flash"}}
    edits = []

    def serve(request: httpx.Request):
        assert request.url == "https://router.example/api/admin/model-aliases"
        assert request.headers["Authorization"] == "Bearer sk-rm-secret"
        if request.method == "GET":
            return httpx.Response(200, json=snapshot)
        assert request.method == "PUT"
        replacement = json.loads(request.content)
        if replacement["revision"] != snapshot["revision"]:
            return httpx.Response(409, json={"detail": "Reload aliases"})
        edits.append(replacement)
        snapshot.update(replacement, revision="b" * 64)
        return httpx.Response(200, json=snapshot)

    app = create_portal_app(_service(tmp_path, transport=httpx.MockTransport(serve)))
    with TestClient(app) as client:
        path = "/api/contexts/hk/model-aliases"
        assert 'id="rm-alias-open"' in client.get("/").text
        read = client.get(path)
        assert read.json() == snapshot
        assert "sk-rm-secret" not in read.text
        updated = {**read.json(), "model_aliases": {"swift": "custom/flash"}}
        result = client.put(path, json=updated)
        assert edits == [updated]
        assert result.json() == snapshot
        assert result.json()["revision"] == "b" * 64
        stale = client.put(path, json=updated)
        assert stale.status_code == 409
        assert stale.json()["detail"] == "Reload aliases"
        assert client.get("/api/contexts/unknown/model-aliases").status_code == 404
        assert "sk-rm-secret" not in result.text


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, {"detail": "Invalid API key"}, "Invalid API key"),
        (403, {}, "Authentication failed"),
        (404, {"detail": "Not Found"}, "server needs an update"),
        (422, {"detail": "Conflicting model ID"}, "Conflicting model ID"),
        (503, {"detail": "Model catalog unavailable. Refresh and retry."}, "Refresh and retry"),
        (503, None, "Model catalog unavailable"),
    ],
)
def test_portal_alias_failures_keep_actionable_errors(tmp_path, status, body, expected):
    def serve(_request):
        if body is None:
            return httpx.Response(status, text="Service Unavailable")
        return httpx.Response(status, json=body)

    app = create_portal_app(_service(tmp_path, transport=httpx.MockTransport(serve)))
    with TestClient(app) as client:
        response = client.get("/api/contexts/hk/model-aliases")
        assert response.status_code == status
        assert expected in response.text


def test_web_search_editor_targets_selected_context_and_preserves_config(tmp_path):
    server = {
        "web_search": "disabled",
        "revision": "a" * 64,
        "auto": {"mode": "task-router"},
        "audit": {"enabled": False},
        "beta_strip": ["existing"],
    }
    writes = []
    providers = [{"id": "other-search", "display_name": "Other", "supports_fetch": True}]

    def serve(request: httpx.Request):
        assert request.headers["Authorization"] == "Bearer sk-rm-secret"
        if request.url == "https://router.example/api/admin/web-search/providers":
            return httpx.Response(200, json={"providers": providers})
        assert request.url == "https://router.example/api/admin/priorities"
        if request.method == "PATCH":
            body = json.loads(request.content)
            writes.append(body)
            server.update(body, revision="b" * 64)
        return httpx.Response(200, json=server)

    with TestClient(
        create_portal_app(_service(tmp_path, transport=httpx.MockTransport(serve)))
    ) as client:
        path = "/api/contexts/hk/web-search"
        initial = client.get(path).json()
        assert initial == {"web_search": "disabled", "revision": "a" * 64, "providers": providers}
        update = {"revision": initial["revision"], "web_search": "other-search"}
        assert client.put(path, json={**update, "web_search": "deepseek"}).status_code == 422
        expected = {**server, **update}
        response = client.put(path, json=update)
        assert response.json() == {
            "web_search": "other-search",
            "revision": "b" * 64,
            "providers": providers,
        }
        assert client.put(path, json=update).status_code == 409
        providers.clear()
        saved = client.get(path).json()
        assert saved["web_search"] == "other-search" and saved["providers"] == []
        assert (
            client.put(path, json={**saved, "providers": initial["providers"]}).status_code == 422
        )
        assert writes == [expected]
        page = client.get("/").text
        assert 'id="rm-search-provider"' in page and 'id="rm-codex-search-mode"' in page
        assert (
            '<span class="rm-choice-meta">Live search requires a provider in Web Search.</span>'
            in page
        )
        assert "searchSave.disabled = !canSaveSearch();" in page
        assert '<option value="deepseek">' not in page


def test_dsh_portal_previews_and_applies_search_without_replacing_main_models(tmp_path):
    home = tmp_path / "isolated-dsh"
    home.mkdir()
    target = home / "cordis.patch.yml"
    original = (
        "- id: agent-default-model\n"
        "  config: {model: existing, provider: other}\n"
        "- id: secret-plugin\n"
        "  config: {apiKey: existing-secret}\n"
    )
    target.write_text(original)
    selected = {"revision": "a" * 64, "web_search": "other-search"}
    providers = [{"id": "other-search", "display_name": "Other", "supports_fetch": True}]
    model = {
        "provider": "acme",
        "id": "acme/fast",
        "operation_capabilities": {"native_anthropic": True},
        "feature_capabilities": {"messages_web_search": True},
    }
    calls = []

    def serve(request: httpx.Request):
        assert request.method == "GET"
        assert request.headers["authorization"] == "Bearer sk-rm-secret"
        calls.append(request.url.path)
        if request.url.path == "/api/admin/web-search/providers":
            return httpx.Response(200, json={"providers": providers})
        if request.url.path == "/api/admin/priorities":
            return httpx.Response(200, json=selected)
        if request.url.path == "/api/admin/models":
            return httpx.Response(200, json={"models": [model, *_catalog()["models"]]})
        raise AssertionError(request.url.path)

    service = _service(
        tmp_path, transport=httpx.MockTransport(serve), environment={"DSH_HOME": str(home)}
    )
    with TestClient(create_portal_app(service)) as client:
        assert client.get("/api/meta").json()["custom_dsh_home"]
        body = {
            "context": "hk",
            "client": "dsh",
            "dsh_search": "standalone",
            "dsh_fetch": "provider",
        }
        preview = client.post("/api/config/preview", json=body)
        assert preview.status_code == 200 and target.read_text() == original
        assert preview.json()["search_provider"] == "Other"
        assert preview.json()["target_path"] == str(target)
        assert "sendOriginalQuestion: false" in preview.json()["content"]
        assert "https://router.example/api/anthropic/v1/tools" in preview.json()["content"]
        assert "existing-secret" not in preview.text and "sk-rm-secret" not in preview.text
        assert not list(home.glob("*.backup.*"))
        providers[0]["supports_fetch"] = False
        assert client.post("/api/config/apply", json=body).status_code == 400
        assert target.read_text() == original
        providers[0]["supports_fetch"] = True
        saved = client.post("/api/config/apply", json=body)
        assert saved.status_code == 200 and saved.json()["content"] == preview.json()["content"]
        assert Path(saved.json()["backup_path"]).read_text() == original
        assert target.read_text().startswith(original)
        assert "fetchProvider: deepseek-fetch-api" in target.read_text()
        assert "/api/admin/models" not in calls
        selected["web_search"] = "disabled"
        assert client.post("/api/config/preview", json=body).status_code == 400
        calls.clear()
        catalog = client.get("/api/contexts/hk/models").json()
        assert catalog["messages_search_models"] == ["acme/fast"]
        messages = {
            **body,
            "dsh_search": "messages",
            "dsh_search_model": "acme/fast",
            "dsh_fetch": "http",
        }
        preview = client.post("/api/config/preview", json=messages)
        saved = client.post("/api/config/apply", json=messages)
        assert saved.status_code == 200 and saved.json()["content"] == preview.json()["content"]
        assert "existing-secret" not in saved.text
        assert "model: acme/fast" in target.read_text()
        assert "searchProvider: deepseek-official" in target.read_text()
        assert "fetchProvider: http" in target.read_text()
        assert target.read_text().startswith(original)
        assert set(calls) == {"/api/admin/models"}
        assert not (home / "settings.yaml").exists()
        for invalid in (
            {"client": "codex"},
            {"level": "project"},
            {"dsh_search_model": "no/such-model"},
            {"standalone_web_search": True},
        ):
            assert (
                client.post("/api/config/preview", json={**messages, **invalid}).status_code == 400
            )


async def test_codex_live_search_config_preview_and_apply(tmp_path):
    service = _service(tmp_path)
    request = PortalConfigRequest(
        context="hk",
        client="codex",
        main_model="openai/gpt-5.6-sol",
        update_model_catalog=False,
        standalone_web_search=True,
    )
    for result in [await service.preview_config(request), await service.apply_config(request)]:
        config = tomllib.loads(result.content)
        assert config["web_search"] == "live"
        assert config["features"]["standalone_web_search"] is True
        assert config["model_providers"]["router-maestro"]["supports_standalone_web_search"]
        assert "sk-rm-secret" not in result.content
