"""Tests for configuration module."""

import json
import os
import tempfile
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
import tomlkit
from rich.console import Console

from router_maestro.cli import config as cli_config
from router_maestro.cli.client_configs import base as cc_base
from router_maestro.cli.client_configs import claude_code as cc_claude
from router_maestro.cli.client_configs import codex as cc_codex
from router_maestro.cli.client_configs.base import (
    ContextWindowChoice,
    IdStyle,
    ModelSelection,
)
from router_maestro.cli.config import (
    _catalog_has_claude_model,
    _context_from_existing_value,
    _display_models,
    _model_key,
    _prompt_endpoint_mode,
    _select_model,
    _with_context_suffix,
)
from router_maestro.config import settings
from router_maestro.config.contexts import ContextConfig, ContextsConfig
from router_maestro.config.providers import CustomProviderConfig, ModelConfig, ProvidersConfig
from router_maestro.config.settings import load_config, save_config


class TestProvidersConfig:
    """Tests for ProvidersConfig."""

    def test_default_config(self):
        """Test default configuration creation."""
        config = ProvidersConfig.get_default()

        # Default config should be empty (no custom providers)
        assert config.providers == {}

    def test_model_config(self):
        """Test ModelConfig creation."""
        model = ModelConfig(name="Test Model")

        assert model.name == "Test Model"

    def test_custom_provider_config(self):
        """Test CustomProviderConfig creation."""
        provider = CustomProviderConfig(
            type="openai-compatible",
            baseURL="https://api.custom.com/v1",
            models={"custom-model": ModelConfig(name="Custom Model")},
        )

        assert provider.type == "openai-compatible"
        assert provider.baseURL == "https://api.custom.com/v1"
        assert "custom-model" in provider.models


class TestContextsConfig:
    """Tests for ContextsConfig."""

    def test_default_config(self):
        """Test default configuration creation."""
        config = ContextsConfig.get_default()

        assert config.current == "local"
        assert "local" in config.contexts
        assert config.contexts["local"].endpoint == "http://localhost:8080"

    def test_context_config(self):
        """Test ContextConfig creation."""
        ctx = ContextConfig(endpoint="https://example.com", api_key="test-key")

        assert ctx.endpoint == "https://example.com"
        assert ctx.api_key == "test-key"


class TestConfigIO:
    """Tests for configuration I/O."""

    def test_save_and_load_config(self):
        """Test saving and loading configuration."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_config.json"

            # Create and save config
            original = ProvidersConfig.get_default()
            save_config(path, original)

            # Verify file exists
            assert path.exists()

            # Load and verify
            loaded = load_config(path, ProvidersConfig, ProvidersConfig.get_default)
            assert loaded.providers.keys() == original.providers.keys()

    @pytest.mark.skipif(
        not hasattr(os, "fchmod"), reason="POSIX permission bits not applicable on this platform"
    )
    def test_save_config_writes_owner_only_permissions(self, tmp_path):
        """Config files may contain API keys and should be owner-readable only."""
        path = tmp_path / "contexts.json"
        config = ContextsConfig(
            current="local",
            contexts={"local": ContextConfig(endpoint="http://localhost:8080", api_key="sk-test")},
        )

        with patch("os.umask", return_value=0):
            save_config(path, config)

        assert path.stat().st_mode & 0o777 == 0o600

    def test_load_creates_default(self):
        """Test that loading non-existent file creates default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nonexistent.json"

            config = load_config(path, ContextsConfig, ContextsConfig.get_default)

            assert config.current == "local"
            assert path.exists()  # Should have created the file

    def test_load_corrupt_json_falls_back_to_default(self, tmp_path):
        """A truncated/corrupt config file must not crash startup."""
        path = tmp_path / "contexts.json"
        path.write_text("{ this is not valid json", encoding="utf-8")

        config = load_config(path, ContextsConfig, ContextsConfig.get_default)
        assert config.current == "local"  # default

    def test_load_empty_file_falls_back_to_default(self, tmp_path):
        """An empty file (e.g. from an interrupted write) loads defaults."""
        path = tmp_path / "contexts.json"
        path.write_text("", encoding="utf-8")

        config = load_config(path, ContextsConfig, ContextsConfig.get_default)
        assert config.current == "local"

    def test_load_validation_error_does_not_log_input_values(self, tmp_path, caplog):
        """Validation errors can include secret values and must not log them."""
        path = tmp_path / "contexts.json"
        secret = "sk-secret-from-invalid-config"
        path.write_text(
            json.dumps(
                {
                    "current": "local",
                    "contexts": {"local": {"endpoint": {"raw": secret}}},
                }
            ),
            encoding="utf-8",
        )

        config = load_config(path, ContextsConfig, ContextsConfig.get_default)

        assert config.current == "local"
        assert secret not in caplog.text
        assert "input_value" not in caplog.text
        assert "contexts.local.endpoint" not in caplog.text

    def test_write_is_atomic_no_partial_file_on_crash(self, tmp_path):
        """If json.dump raises mid-write, the existing file is left intact."""
        import pytest

        from router_maestro.config.settings import write_json_owner_only

        path = tmp_path / "data.json"
        write_json_owner_only(path, {"good": True})

        class _Unserializable:
            pass

        # Serialization must fail, and the original file must survive unchanged.
        with pytest.raises(TypeError):
            write_json_owner_only(path, {"bad": _Unserializable()})

        assert json.loads(path.read_text()) == {"good": True}
        # No leftover temp files in the directory.
        assert list(tmp_path.glob("*.tmp")) == []


class TestProvidersConfigIO:
    """Compatibility and isolation behavior for on-disk custom providers."""

    @staticmethod
    def _provider(*, options=None):
        return {
            "type": "openai-compatible",
            "baseURL": "https://example.invalid/v1",
            "models": {"model": {"name": "Model"}},
            "options": options or {},
        }

    @staticmethod
    def _write(path: Path, providers) -> bytes:
        path.write_text(json.dumps({"providers": providers}), encoding="utf-8")
        return path.read_bytes()

    def test_missing_providers_file_creates_default(self, tmp_path, monkeypatch):
        path = tmp_path / "providers.json"
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        config = settings.load_providers_config()

        assert config.providers == {}
        assert json.loads(path.read_text(encoding="utf-8")) == {"providers": {}}

    def test_unknown_options_round_trip_without_load_rewriting_source(
        self,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        path = tmp_path / "providers.json"
        original = self._write(
            path,
            {
                "healthy": self._provider(options={"allow_unauthenticated": True}),
                "legacy": self._provider(
                    options={
                        "api_key_env": "LEGACY_API_KEY",
                        "request_timeout": 45,
                        "compatibility": {"mode": "old"},
                    }
                ),
            },
        )
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        loaded = settings.load_providers_config()

        assert set(loaded.providers) == {"healthy", "legacy"}
        assert path.read_bytes() == original
        assert loaded.providers["legacy"].options.model_dump(mode="json") == {
            "api_key_env": "LEGACY_API_KEY",
            "allow_unauthenticated": False,
            "request_timeout": 45,
            "compatibility": {"mode": "old"},
        }
        assert "legacy" in caplog.text
        assert "compatibility" in caplog.text
        assert "request_timeout" in caplog.text
        assert "mode" not in caplog.text

        settings.save_providers_config(loaded)
        reloaded = settings.load_providers_config()

        assert reloaded.model_dump(mode="json") == loaded.model_dump(mode="json")

    def test_unknown_option_log_escapes_control_characters_without_values(
        self,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        path = tmp_path / "providers.json"
        legacy_key = "legacy\nFORGED\toption"
        secret = "sk-secret-legacy-option-value"
        self._write(
            path,
            {
                "legacy": self._provider(
                    options={legacy_key: {"nested-secret": secret}},
                )
            },
        )
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        loaded = settings.load_providers_config()

        assert loaded.providers["legacy"].options.model_dump(mode="json")[legacy_key] == {
            "nested-secret": secret
        }
        assert repr(legacy_key) in caplog.text
        assert "legacy\nFORGED" not in caplog.text
        assert secret not in caplog.text
        assert "nested-secret" not in caplog.text

    def test_invalid_known_option_skips_only_that_provider_with_safe_diagnostics(
        self,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        path = tmp_path / "providers.json"
        secret = "sk-secret-invalid-env-name"
        original = self._write(
            path,
            {
                "healthy": self._provider(options={"allow_unauthenticated": True}),
                "broken": self._provider(options={"api_key_env": secret}),
            },
        )
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        loaded = settings.load_providers_config()

        assert set(loaded.providers) == {"healthy"}
        assert path.read_bytes() == original
        assert "broken" in caplog.text
        assert "options.api_key_env" in caplog.text
        assert "string_pattern_mismatch" in caplog.text
        assert secret not in caplog.text
        assert "input_value" not in caplog.text

    def test_validation_log_redacts_dynamic_model_id_from_location(
        self,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        path = tmp_path / "providers.json"
        secret = "sk-secret-model-id"
        malicious_model_id = f"model\nFORGED\t{secret}"
        provider = self._provider()
        provider["models"] = {malicious_model_id: {"name": {"invalid": True}}}
        self._write(path, {"broken": provider})
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        loaded = settings.load_providers_config()

        assert loaded.providers == {}
        assert "models.<model-id>.name:string_type" in caplog.text
        assert malicious_model_id not in caplog.text
        assert "model\nFORGED" not in caplog.text
        assert secret not in caplog.text
        assert "input_value" not in caplog.text

    def test_reserved_and_duplicate_names_are_isolated_deterministically(
        self,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        path = tmp_path / "providers.json"
        self._write(
            path,
            {
                "healthy": self._provider(),
                "OpenAI": self._provider(),
                "First": self._provider(options={"api_key_env": "FIRST_API_KEY"}),
                "first": self._provider(options={"api_key_env": "SECOND_API_KEY"}),
                "later": self._provider(),
            },
        )
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        loaded = settings.load_providers_config()

        assert list(loaded.providers) == ["healthy", "First", "later"]
        assert loaded.providers["First"].options.api_key_env == "FIRST_API_KEY"
        assert "OpenAI" in caplog.text
        assert "reserved_provider_name" in caplog.text
        assert "first" in caplog.text
        assert "duplicate_provider_name" in caplog.text

    @pytest.mark.parametrize(
        "contents",
        [
            "{this is not json",
            json.dumps(["not", "an", "object"]),
            json.dumps({"providers": ["not", "a", "mapping"]}),
        ],
    )
    def test_malformed_provider_documents_fall_back_without_rewriting(
        self,
        contents,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        path = tmp_path / "providers.json"
        path.write_text(contents, encoding="utf-8")
        original = path.read_bytes()
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        loaded = settings.load_providers_config()

        assert loaded.providers == {}
        assert path.read_bytes() == original
        assert contents not in caplog.text

    def test_non_utf8_provider_document_falls_back_without_rewriting(
        self,
        tmp_path,
        monkeypatch,
        caplog,
    ):
        path = tmp_path / "providers.json"
        original = b"\xff\xfeinvalid-provider-config"
        path.write_bytes(original)
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        loaded = settings.load_providers_config()

        assert loaded.providers == {}
        assert path.read_bytes() == original
        assert "invalid_encoding" in caplog.text
        assert "invalid-provider-config" not in caplog.text

    def test_provider_file_os_error_falls_back_without_replacing_path(
        self,
        tmp_path,
        monkeypatch,
    ):
        path = tmp_path / "providers.json"
        path.mkdir()
        monkeypatch.setattr(settings, "PROVIDERS_FILE", path)

        loaded = settings.load_providers_config()

        assert loaded.providers == {}
        assert path.is_dir()


class TestSelectModel:
    """Tests for _select_model helper in CLI config."""

    def _make_models(self):
        return [
            {"provider": "github-copilot", "id": "gpt-4o", "name": "GPT-4o"},
            {"provider": "github-copilot", "id": "claude-opus-4.6", "name": "Claude Opus 4.6"},
        ]

    def test_returns_provider_id(self, monkeypatch):
        """Standard selection returns provider/id format."""
        monkeypatch.setattr("router_maestro.cli.config.Prompt.ask", lambda *a, **kw: "1")
        result = _select_model(self._make_models(), "Pick")
        assert result == "github-copilot/gpt-4o"

    def test_qualified_server_id_is_not_double_prefixed(self, monkeypatch):
        monkeypatch.setattr("router_maestro.cli.config.Prompt.ask", lambda *a, **kw: "1")
        models = [
            {
                "provider": "github-copilot",
                "id": "github-copilot/gpt-5.5",
                "name": "GPT-5.5",
            }
        ]

        assert _select_model(models, "Pick") == "github-copilot/gpt-5.5"
        assert _model_key(models[0]) == "github-copilot/gpt-5.5"

    def test_display_uses_qualified_server_id_once(self, monkeypatch):
        output = Console(record=True, width=120)
        monkeypatch.setattr(cc_base, "console", output)

        _display_models(
            [
                {
                    "provider": "github-copilot",
                    "id": "github-copilot/gpt-5.5",
                    "name": "GPT-5.5",
                }
            ]
        )

        rendered = output.export_text()
        assert "github-copilot/gpt-5.5" in rendered
        assert "github-copilot/github-copilot/gpt-5.5" not in rendered

    def test_returns_custom_key(self, monkeypatch):
        """Selection of model with custom_key returns the custom key."""
        models = [
            *self._make_models(),
            {
                "provider": "github-copilot",
                "id": "custom-model",
                "name": "Custom model",
                "custom_key": "custom-wire-key",
            },
        ]
        monkeypatch.setattr("router_maestro.cli.config.Prompt.ask", lambda *a, **kw: "3")
        result = _select_model(models, "Pick")
        assert result == "custom-wire-key"

    def test_explicit_wire_key_keeps_display_and_provider_qualified_value(
        self,
        monkeypatch,
    ):
        models = [
            {
                "provider": "github-copilot",
                "id": "gpt-5.6-sol",
                "name": "GPT 5.6 Sol",
                "display_key": "gpt-5.6-sol[1m]",
                "wire_key": "github-copilot/gpt-5.6-sol[1m]",
            }
        ]
        synthetic = models[0]
        monkeypatch.setattr("router_maestro.cli.config.Prompt.ask", lambda *a, **kw: "1")

        assert synthetic["display_key"] == "gpt-5.6-sol[1m]"
        assert _model_key(synthetic) == "github-copilot/gpt-5.6-sol[1m]"
        assert _select_model(models, "Pick") == "github-copilot/gpt-5.6-sol[1m]"

    def test_auto_routing(self, monkeypatch):
        """Choice 0 returns router-maestro for auto-routing."""
        monkeypatch.setattr("router_maestro.cli.config.Prompt.ask", lambda *a, **kw: "0")
        result = _select_model(self._make_models(), "Pick")
        assert result == "router-maestro"

    def test_out_of_bounds_falls_back_to_auto_routing(self, monkeypatch):
        """Out-of-range selection falls back to auto-routing."""
        monkeypatch.setattr("router_maestro.cli.config.Prompt.ask", lambda *a, **kw: "99")
        result = _select_model(self._make_models(), "Pick")
        assert result == "router-maestro"

    def test_non_numeric_input_falls_back_to_auto_routing(self, monkeypatch):
        """Non-numeric input falls back to auto-routing."""
        monkeypatch.setattr("router_maestro.cli.config.Prompt.ask", lambda *a, **kw: "gpt-4o")
        result = _select_model(self._make_models(), "Pick")
        assert result == "router-maestro"


class TestClaudeContextHints:
    def test_catalog_detection_uses_real_claude_models(self):
        assert _catalog_has_claude_model(
            [{"provider": "github-copilot", "id": "claude-opus-4.6", "name": "Claude"}]
        )
        assert not _catalog_has_claude_model(
            [{"provider": "github-copilot", "id": "gpt-5.6-sol", "name": "GPT"}]
        )

    @pytest.mark.parametrize(
        "model",
        ["github-copilot/gpt-5.6-sol", "gpt-5.6-sol", "claude-opus-4-6"],
    )
    def test_one_million_suffix_applies_to_any_model(self, model):
        assert _with_context_suffix(model, ContextWindowChoice.CONTEXT_1M) == f"{model}[1m]"

    def test_one_million_suffix_is_not_duplicated(self):
        assert (
            _with_context_suffix("gpt-5.6-sol[1m]", ContextWindowChoice.CONTEXT_1M)
            == "gpt-5.6-sol[1m]"
        )

    def test_standard_context_keeps_model_unchanged(self):
        assert (
            _with_context_suffix("github-copilot/gpt-5.6-sol", ContextWindowChoice.DEFAULT)
            == "github-copilot/gpt-5.6-sol"
        )

    def test_existing_suffix_and_auto_compact_restore_context_choice(self):
        assert (
            _context_from_existing_value("github-copilot/gpt-5.6-sol[1m]")
            is ContextWindowChoice.CONTEXT_1M
        )
        assert (
            _context_from_existing_value("github-copilot/gpt-5.6-sol", auto_compact_window="200000")
            is ContextWindowChoice.CONTEXT_200K
        )


@pytest.mark.parametrize(
    "model_id",
    ["claude-opus-4.6", "github-copilot/claude-opus-4.6"],
    ids=["legacy-bare", "qualified-server"],
)
def test_claude_endpoint_prompt_recognizes_bare_upstream_id(monkeypatch, model_id):
    monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: "2")

    assert (
        _prompt_endpoint_mode(
            {
                "provider": "github-copilot",
                "id": model_id,
                "name": "Claude Opus 4.6",
            }
        )
        is True
    )


class TestEndpointPromptLiveCatalogGating:
    """The beta-endpoint prompts must gate on the server's live
    ``operation_capabilities`` when present (so newly-added GHC models are
    recognized in real time), and fall back to the model-name heuristic only
    when the field is absent (older server)."""

    @staticmethod
    def _select_beta(monkeypatch) -> None:
        monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: "2")

    def test_claude_prompt_uses_live_native_anthropic_capability(self, monkeypatch):
        self._select_beta(monkeypatch)
        # A brand-new Copilot model whose NAME is not "claude-*" but whose live
        # catalog advertises native_anthropic → prompt is offered.
        assert (
            _prompt_endpoint_mode(
                {
                    "provider": "github-copilot",
                    "id": "anthropic-next",
                    "name": "New Claude",
                    "operation_capabilities": {"native_anthropic": True},
                }
            )
            is True
        )

    def test_claude_prompt_blocks_when_live_capability_false(self, monkeypatch):
        self._select_beta(monkeypatch)
        # A claude-named model whose live catalog says native_anthropic is
        # unsupported → prompt suppressed despite the name.
        assert (
            _prompt_endpoint_mode(
                {
                    "provider": "github-copilot",
                    "id": "claude-opus-4.6",
                    "name": "Claude Opus 4.6",
                    "operation_capabilities": {"native_anthropic": False},
                }
            )
            is False
        )

    def test_codex_prompt_uses_live_responses_capability(self, monkeypatch):
        self._select_beta(monkeypatch)
        # A brand-new model not in RESPONSES_ELIGIBLE_MODELS but advertising
        # /responses in the live catalog → prompt offered.
        assert (
            cc_codex._prompt_endpoint_mode(
                {
                    "provider": "github-copilot",
                    "id": "gpt-6-preview",
                    "name": "GPT-6 Preview",
                    "operation_capabilities": {"responses": True},
                }
            )
            is True
        )

    def test_codex_prompt_blocks_when_live_capability_false(self, monkeypatch):
        self._select_beta(monkeypatch)
        assert (
            cc_codex._prompt_endpoint_mode(
                {
                    "provider": "github-copilot",
                    "id": "gpt-5.5",
                    "name": "GPT-5.5",
                    "operation_capabilities": {"responses": False},
                }
            )
            is False
        )

    def test_codex_prompt_falls_back_to_name_when_field_absent(self, monkeypatch):
        self._select_beta(monkeypatch)
        # No operation_capabilities (older server) → name heuristic applies.
        assert (
            cc_codex._prompt_endpoint_mode(
                {"provider": "github-copilot", "id": "gpt-5.5", "name": "GPT-5.5"}
            )
            is True
        )
        assert (
            cc_codex._prompt_endpoint_mode(
                {"provider": "github-copilot", "id": "gpt-4o", "name": "GPT-4o"}
            )
            is False
        )

    def test_model_operation_support_helper(self):
        assert (
            cc_base._model_operation_support(
                {"operation_capabilities": {"responses": True}}, "responses"
            )
            is True
        )
        assert (
            cc_base._model_operation_support(
                {"operation_capabilities": {"responses": False}}, "responses"
            )
            is False
        )
        # Field absent → unknown (None) so callers apply their own fallback.
        assert cc_base._model_operation_support({"id": "gpt-5.5"}, "responses") is None


class TestContextWindowPrompt:
    def test_auto_route_uses_client_default_without_prompt(self, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError("context prompt must not run for auto-routing")

        monkeypatch.setattr(cc_claude.Prompt, "ask", fail)
        assert (
            cc_claude._select_context_window(
                None,
                label="main",
                main=True,
                default=ContextWindowChoice.CONTEXT_1M,
            )
            is ContextWindowChoice.DEFAULT
        )

    def test_numeric_fallback_selects_one_million_for_any_model(self, monkeypatch):
        monkeypatch.setattr(cc_claude, "supports_dropdowns", lambda: False)
        monkeypatch.setattr(cc_claude.Prompt, "ask", lambda *args, **kwargs: "1m")
        model = {"provider": "github-copilot", "id": "gpt-5.6-sol", "name": "GPT"}
        assert (
            cc_claude._select_context_window(
                model,
                label="main",
                main=True,
                default=ContextWindowChoice.DEFAULT,
            )
            is ContextWindowChoice.CONTEXT_1M
        )

    def test_server_auto_model_uses_advertised_context_options(self, monkeypatch):
        monkeypatch.setattr(cc_claude, "supports_dropdowns", lambda: False)
        monkeypatch.setattr(cc_claude.Prompt, "ask", lambda *args, **kwargs: "1m")
        model = {
            "provider": "router-maestro",
            "id": "router-maestro",
            "name": "Router-Maestro Auto",
            "virtual": True,
            "context_window_options": [
                {"tier": "default", "max_prompt_tokens": 272_000, "is_default": True},
                {"tier": "long_context", "max_prompt_tokens": 922_000, "is_default": False},
            ],
        }

        choice = cc_claude._select_context_window(
            model,
            label="main",
            main=True,
            default=ContextWindowChoice.DEFAULT,
        )

        assert choice is ContextWindowChoice.CONTEXT_1M
        assert cc_base._model_key(model) == "router-maestro"
        assert cc_claude._with_context_suffix("router-maestro", choice) == "router-maestro[1m]"


class _StubAdminClient:
    endpoint = "http://localhost:8080"


def _stub_bundled_codex_catalog() -> dict:
    return {
        "models": [
            {
                "slug": "gpt-5.6-terra",
                "display_name": "GPT-5.6-Terra",
                "description": "Bundled baseline",
                "base_instructions": "version-aligned bundled instructions",
                "context_window": 400_000,
                "max_context_window": 1_050_000,
                "supports_search_tool": True,
                "shell_type": "shell_command",
                "tool_mode": "code_mode_only",
                "multi_agent_version": "v2",
                "default_reasoning_level": "medium",
                "supported_reasoning_levels": [
                    {"effort": "low", "description": "baseline low"},
                    {"effort": "medium", "description": "baseline medium"},
                    {"effort": "ultra", "description": "baseline ultra"},
                ],
                "input_modalities": ["text", "image"],
            }
        ]
    }


def _setup_codex_env(
    monkeypatch,
    tmp_path: Path,
    *,
    level_choice: str,
    model_choice: str = "1",
    prefix_choice: str = "yes",
    backup_yes: bool = False,
    update_catalog: bool = True,
):
    """Patch the world for an in-process call to ``cli_config.codex_config()``.

    ``level_choice`` is "1" (user) or "2" (project). ``model_choice`` is the
    1-indexed table choice (or "0" for auto-routing). ``prefix_choice`` is the
    final interactive answer ("yes" keeps provider/model, "no" writes a bare ID).
    ``backup_yes`` controls the response to the backup prompt that fires when the
    target file exists.
    """
    home = tmp_path / "home"
    cwd = tmp_path / "project"
    home.mkdir()
    cwd.mkdir()
    monkeypatch.setattr(cli_config.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(cli_config.Path, "cwd", classmethod(lambda cls: cwd))

    fake_models = [
        {"provider": "github-copilot", "id": "gpt-5.5", "name": "GPT-5.5"},
        {"provider": "github-copilot", "id": "claude-opus-4.6", "name": "Claude Opus 4.6"},
    ]
    monkeypatch.setattr(cc_base, "_fetch_and_display_models", lambda: list(fake_models))
    monkeypatch.setattr(cc_base, "get_admin_client", lambda: _StubAdminClient())
    monkeypatch.setattr(
        cc_codex,
        "_load_bundled_codex_catalog",
        lambda: json.loads(json.dumps(_stub_bundled_codex_catalog())),
    )

    answers = iter([level_choice, model_choice, prefix_choice])
    monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: next(answers))

    def confirm(prompt, *args, **kwargs):
        del args, kwargs
        if "Refresh router-maestro-models.json" in str(prompt):
            return update_catalog
        return backup_yes

    monkeypatch.setattr(cli_config.Confirm, "ask", confirm)

    return home, cwd


def _qualified_server_models() -> list[dict]:
    return [
        {
            "provider": "github-copilot",
            "id": "github-copilot/gpt-5.5",
            "name": "GPT-5.5",
        },
        {
            "provider": "github-copilot",
            "id": "github-copilot/claude-opus-4.6",
            "name": "Claude Opus 4.6",
        },
        {
            "provider": "github-copilot",
            "id": "github-copilot/gemini-2.5-pro",
            "name": "Gemini 2.5 Pro",
        },
    ]


class TestCodexConfig:
    """Tests for ``router-maestro config codex`` (the ``codex_config`` CLI command)."""

    def test_user_level_writes_full_config(self, tmp_path, monkeypatch):
        """User-level scope writes ``model``, ``model_provider``, and the provider table."""
        home, _ = _setup_codex_env(monkeypatch, tmp_path, level_choice="1")

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        user_path = home / ".codex" / "config.toml"
        assert user_path.exists()
        with open(user_path, "rb") as f:
            data = tomllib.load(f)
        assert data["model"] == "github-copilot/gpt-5.5"
        assert data["model_provider"] == "router-maestro"
        catalog_path = home / ".codex" / "router-maestro-models.json"
        assert data["model_catalog_json"] == str(catalog_path)
        with open(catalog_path, encoding="utf-8") as f:
            catalog = json.load(f)
        assert {model["slug"] for model in catalog["models"]} == {
            "gpt-5.6-terra",
            "github-copilot/gpt-5.5",
            "github-copilot/claude-opus-4.6",
        }
        assert {model["slug"]: model["display_name"] for model in catalog["models"]} == {
            "gpt-5.6-terra": "GPT-5.6-Terra",
            "github-copilot/gpt-5.5": "GPT 5.5",
            "github-copilot/claude-opus-4.6": "Claude Opus 4.6",
        }
        provider = data["model_providers"]["router-maestro"]
        assert provider == {
            "name": "Router Maestro",
            "base_url": "http://localhost:8080/api/openai/v1",
            "env_key": "ROUTER_MAESTRO_API_KEY",
            "wire_api": "responses",
        }

    def test_generated_catalog_uses_server_context_metadata(self, monkeypatch):
        monkeypatch.setattr(
            cc_codex,
            "_load_bundled_codex_catalog",
            lambda: _stub_bundled_codex_catalog(),
        )
        model = {
            "provider": "github-copilot",
            "id": "github-copilot/grok-4.6",
            "name": "Grok 4.6",
            "max_output_tokens": 128_000,
            "max_context_window_tokens": 500_000,
            "context_window_options": [
                {"tier": "default", "max_prompt_tokens": 200_000, "is_default": True},
                {
                    "tier": "long_context",
                    "max_prompt_tokens": 372_000,
                    "is_default": False,
                },
            ],
            "feature_capabilities": {"parallel_tools": True, "vision": False},
            "reasoning_effort_values": ["none", "minimal", "low", "high", "xhigh"],
        }

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        entry = next(item for item in catalog["models"] if item["slug"].endswith("grok-4.6"))
        assert entry["base_instructions"] == "version-aligned bundled instructions"
        assert entry["context_window"] == 372_000
        assert entry["max_context_window"] == 500_000
        assert entry["supports_search_tool"] is False
        assert entry["shell_type"] == "default"
        assert "tool_mode" not in entry
        assert "multi_agent_version" not in entry
        assert entry["supports_parallel_tool_calls"] is True
        assert entry["input_modalities"] == ["text"]
        assert entry["default_reasoning_level"] == "minimal"
        assert [item["effort"] for item in entry["supported_reasoning_levels"]] == [
            "minimal",
            "low",
            "high",
            "xhigh",
        ]

    @pytest.mark.parametrize(
        ("model_id", "prompt", "total"),
        [
            ("gpt-6-astra", 872_000, 1_000_000),
            ("gpt-5.6-sol-fast", 922_000, 1_050_000),
            ("router-maestro", 922_000, 1_050_000),
        ],
    )
    def test_generated_catalog_keeps_prompt_and_total_window_semantics(
        self,
        monkeypatch,
        model_id,
        prompt,
        total,
    ):
        monkeypatch.setattr(
            cc_codex,
            "_load_bundled_codex_catalog",
            lambda: _stub_bundled_codex_catalog(),
        )
        model = {
            "provider": "router-maestro" if model_id == "router-maestro" else "github-copilot",
            "id": model_id,
            "name": model_id,
            "virtual": model_id == "router-maestro",
            "max_prompt_tokens": prompt,
            "max_output_tokens": 128_000,
            "max_context_window_tokens": total,
            "context_window_options": [
                {"tier": "default", "max_prompt_tokens": 272_000, "is_default": True},
                {"tier": "long_context", "max_prompt_tokens": prompt, "is_default": False},
            ],
        }

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        slug = model_id if model_id == "router-maestro" else f"github-copilot/{model_id}"
        entry = next(item for item in catalog["models"] if item["slug"] == slug)
        assert entry["context_window"] == prompt
        assert entry["max_context_window"] == total

    def test_generated_catalog_derives_deepseek_codex_prompt_from_total(self, monkeypatch):
        monkeypatch.setattr(
            cc_codex,
            "_load_bundled_codex_catalog",
            lambda: _stub_bundled_codex_catalog(),
        )
        model = {
            "provider": "deepseek",
            "id": "deepseek/deepseek-flash",
            "name": "DeepSeek-V4.1-Flash",
            "max_prompt_tokens": None,
            "max_output_tokens": 384_000,
            "max_context_window_tokens": 1_000_000,
            "context_window_options": [],
        }

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        entry = next(
            item for item in catalog["models"] if item["slug"] == "deepseek/deepseek-flash"
        )
        assert entry["context_window"] == 616_000
        assert entry["max_context_window"] == 1_000_000

    def test_generated_catalog_strips_internal_only_display_suffix(self, monkeypatch):
        monkeypatch.setattr(
            cc_codex,
            "_load_bundled_codex_catalog",
            lambda: _stub_bundled_codex_catalog(),
        )
        model = {
            "provider": "github-copilot",
            "id": "github-copilot/gpt-5.6-sol-fast",
            "name": "GPT-5.6 Sol Fast (Internal only)",
        }

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        entry = next(
            item for item in catalog["models"] if item["slug"] == "github-copilot/gpt-5.6-sol-fast"
        )
        assert entry["display_name"] == "GPT 5.6 Sol Fast"
        assert entry["description"] == "GPT 5.6 Sol Fast via Router-Maestro"
        assert model["name"] == "GPT-5.6 Sol Fast (Internal only)"

    @pytest.mark.parametrize(
        ("provider", "model_id", "name", "expected"),
        [
            ("github-copilot", "gpt-5.6-terra", "GPT-5.6-Terra", "GPT 5.6-Terra"),
            ("github-copilot", "gpt-5.3-codex", "GPT-5.3-Codex", "GPT 5.3-Codex"),
            ("github-copilot", "gpt-5-mini", "GPT-5 mini", "GPT 5 mini"),
            ("openai", "gpt-5.5", "GPT-5.5", "GPT 5.5"),
            ("github-copilot", "gpt-6-astra", "GPT 6 Astra", "GPT 6 Astra"),
            ("github-copilot", "gpt-5.5", "Custom GPT-5.5", "Custom GPT-5.5"),
            ("github-copilot", "mai-code-1.1-flash", "MAI-Code-1.1-Flash", "MAI-Code-1.1-Flash"),
        ],
    )
    def test_generated_catalog_normalizes_only_rm_gpt_display_names(
        self, monkeypatch, provider, model_id, name, expected
    ):
        bundled = _stub_bundled_codex_catalog()
        monkeypatch.setattr(cc_codex, "_load_bundled_codex_catalog", lambda: bundled)
        model = {"provider": provider, "id": model_id, "name": name}

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        assert catalog["models"][:-1] == bundled["models"]
        assert bundled == _stub_bundled_codex_catalog()
        entry = catalog["models"][-1]
        assert entry["slug"] == f"{provider}/{model_id}"
        assert entry["display_name"] == expected
        assert entry["description"] == f"{expected} via Router-Maestro"
        assert model == {"provider": provider, "id": model_id, "name": name}

    @pytest.mark.parametrize("name", [None, "", "   ", "(Internal only)", 42])
    def test_generated_catalog_preserves_slug_fallback(self, monkeypatch, name):
        monkeypatch.setattr(cc_codex, "_load_bundled_codex_catalog", _stub_bundled_codex_catalog)
        model = {"provider": "github-copilot", "id": "gpt-5.5", "name": name}

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        entry = catalog["models"][-1]
        assert entry["slug"] == "github-copilot/gpt-5.5"
        assert entry["display_name"] == entry["slug"]
        assert model["name"] == name

    def test_generated_astra_catalog_exposes_codex_ultra_as_xhigh_multi_agent(self, monkeypatch):
        monkeypatch.setattr(
            cc_codex,
            "_load_bundled_codex_catalog",
            lambda: _stub_bundled_codex_catalog(),
        )
        upstream_efforts = ["low", "medium", "high", "xhigh", "max"]
        model = {
            "provider": "github-copilot",
            "id": "github-copilot/gpt-6-astra",
            "name": "GPT-6 Astra",
            "reasoning_effort_values": upstream_efforts,
        }

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        entry = next(
            item for item in catalog["models"] if item["slug"] == "github-copilot/gpt-6-astra"
        )
        assert [item["effort"] for item in entry["supported_reasoning_levels"]] == [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
            "ultra",
        ]
        assert entry["multi_agent_version"] == "v2"
        assert entry["multi_agent_reasoning_effort"] == "xhigh"
        assert model["reasoning_effort_values"] == upstream_efforts

    @pytest.mark.parametrize(
        ("model_id", "virtual"),
        [
            ("github-copilot/gpt-5.6-sol", False),
            ("github-copilot/gpt-5.6-sol-fast", False),
            ("github-copilot/gpt-5.6-terra", False),
            ("router-maestro", True),
        ],
    )
    def test_generated_sol_family_and_auto_catalogs_expose_codex_ultra(
        self, monkeypatch, model_id, virtual
    ):
        monkeypatch.setattr(
            cc_codex,
            "_load_bundled_codex_catalog",
            lambda: _stub_bundled_codex_catalog(),
        )
        model = {
            "provider": "router-maestro" if virtual else "github-copilot",
            "id": model_id,
            "name": "Router-Maestro Auto" if virtual else model_id.rsplit("/", 1)[-1],
            "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
            "virtual": virtual,
        }

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        entry = next(item for item in catalog["models"] if item["slug"] == model_id)
        assert [item["effort"] for item in entry["supported_reasoning_levels"]][-2:] == [
            "max",
            "ultra",
        ]
        assert entry["multi_agent_version"] == "v2"
        assert "multi_agent_reasoning_effort" not in entry

    @pytest.mark.parametrize(
        "model_id",
        [
            "github-copilot/gpt-5.6-luna",
            "github-copilot/gpt-5.5",
            "github-copilot/grok-4.6",
        ],
    )
    def test_generated_other_catalogs_do_not_gain_codex_ultra(self, monkeypatch, model_id):
        monkeypatch.setattr(
            cc_codex,
            "_load_bundled_codex_catalog",
            lambda: _stub_bundled_codex_catalog(),
        )
        model = {
            "provider": "github-copilot",
            "id": model_id,
            "name": model_id.rsplit("/", 1)[-1],
            "reasoning_effort_values": ["none", "low", "medium", "high", "xhigh", "max"],
        }

        catalog = cc_codex._build_codex_model_catalog([model])

        assert catalog is not None
        entry = next(item for item in catalog["models"] if item["slug"] == model_id)
        assert "ultra" not in [item["effort"] for item in entry["supported_reasoning_levels"]]
        assert "multi_agent_version" not in entry
        assert "multi_agent_reasoning_effort" not in entry

    def test_user_level_can_skip_model_catalog_update(self, tmp_path, monkeypatch):
        home, _ = _setup_codex_env(
            monkeypatch,
            tmp_path,
            level_choice="1",
            update_catalog=False,
        )
        catalog_path = home / ".codex" / "router-maestro-models.json"
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        catalog_path.write_text('{"sentinel": true}\n', encoding="utf-8")

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        assert json.loads(catalog_path.read_text(encoding="utf-8")) == {"sentinel": True}
        with open(home / ".codex" / "config.toml", "rb") as file:
            config = tomllib.load(file)
        assert "model_catalog_json" not in config

    def test_failed_project_catalog_update_does_not_write_broken_pointer(
        self, tmp_path, monkeypatch
    ):
        home, cwd = _setup_codex_env(monkeypatch, tmp_path, level_choice="2")
        monkeypatch.setattr(cc_codex, "_load_bundled_codex_catalog", lambda: None)

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        assert not (home / ".codex" / "router-maestro-models.json").exists()
        with open(cwd / ".codex" / "config.toml", "rb") as file:
            project_config = tomllib.load(file)
        assert project_config == {"model": "github-copilot/gpt-5.5"}

    def test_project_level_can_refresh_user_model_catalog(self, tmp_path, monkeypatch):
        home, cwd = _setup_codex_env(monkeypatch, tmp_path, level_choice="2")

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        catalog_path = home / ".codex" / "router-maestro-models.json"
        assert catalog_path.exists()
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        assert "github-copilot/gpt-5.5" in {model["slug"] for model in catalog["models"]}
        with open(cwd / ".codex" / "config.toml", "rb") as file:
            project_config = tomllib.load(file)
        assert project_config == {
            "model": "github-copilot/gpt-5.5",
            "model_catalog_json": str(home / ".codex" / "router-maestro-models.json"),
        }

    def test_old_beta_endpoint_choice_now_writes_stable_base_url(self, tmp_path, monkeypatch):
        """New configs use the stable dispatcher even if an old extra requests beta."""
        home, _ = _setup_codex_env(monkeypatch, tmp_path, level_choice="1")

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        with open(home / ".codex" / "config.toml", "rb") as f:
            data = tomllib.load(f)
        provider = data["model_providers"]["router-maestro"]
        assert provider["base_url"] == "http://localhost:8080/api/openai/v1"

    def test_user_level_removes_stale_global_context_overrides(self, tmp_path, monkeypatch):
        home, _ = _setup_codex_env(
            monkeypatch,
            tmp_path,
            level_choice="1",
            update_catalog=False,
        )
        config_path = home / ".codex" / "config.toml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            "model_context_window = 400000\n"
            "model_auto_compact_token_limit = 380000\n"
            'unrelated = "keep"\n',
            encoding="utf-8",
        )

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        with open(config_path, "rb") as file:
            data = tomllib.load(file)
        assert "model_context_window" not in data
        assert "model_auto_compact_token_limit" not in data
        assert data["unrelated"] == "keep"

    def test_qualified_server_model_writes_single_provider_prefix(self, tmp_path, monkeypatch):
        home, _ = _setup_codex_env(monkeypatch, tmp_path, level_choice="1")
        monkeypatch.setattr(
            cc_base,
            "_fetch_and_display_models",
            lambda: _qualified_server_models(),
        )

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        with open(home / ".codex" / "config.toml", "rb") as f:
            data = tomllib.load(f)
        assert data["model"] == "github-copilot/gpt-5.5"

    def test_project_level_writes_only_model(self, tmp_path, monkeypatch):
        """Project-level scope must NOT write ``model_provider``/``model_providers``."""
        home, cwd = _setup_codex_env(monkeypatch, tmp_path, level_choice="2")

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        project_path = cwd / ".codex" / "config.toml"
        assert project_path.exists()
        with open(project_path, "rb") as f:
            data = tomllib.load(f)
        assert data == {
            "model": "github-copilot/gpt-5.5",
            "model_catalog_json": str(home / ".codex" / "router-maestro-models.json"),
        }

    def test_project_level_self_heals_stale_keys(self, tmp_path, monkeypatch):
        """Re-running at project level strips the unsupported keys older versions wrote."""
        _, cwd = _setup_codex_env(
            monkeypatch, tmp_path, level_choice="2", model_choice="2", backup_yes=False
        )

        project_path = cwd / ".codex" / "config.toml"
        project_path.parent.mkdir(parents=True, exist_ok=True)
        stale = tomlkit.document()
        stale["model"] = "github-copilot/old-model"
        stale["model_provider"] = "router-maestro"
        providers = tomlkit.table()
        rm_table = tomlkit.table()
        rm_table["name"] = "Router Maestro"
        rm_table["base_url"] = "http://stale/v1"
        rm_table["env_key"] = "ROUTER_MAESTRO_API_KEY"
        rm_table["wire_api"] = "responses"
        providers["router-maestro"] = rm_table
        stale["model_providers"] = providers
        # Unrelated key the user might have hand-added — must survive untouched.
        stale["model_context_window"] = 400000
        stale["model_auto_compact_token_limit"] = 380000
        with open(project_path, "w", encoding="utf-8") as f:
            f.write(tomlkit.dumps(stale))

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        with open(project_path, "rb") as f:
            data = tomllib.load(f)
        assert data["model"] == "github-copilot/claude-opus-4.6"
        assert "model_provider" not in data
        assert "model_providers" not in data
        assert data["model_context_window"] == 400000
        assert data["model_auto_compact_token_limit"] == 380000
        assert data["model_catalog_json"].endswith("/.codex/router-maestro-models.json")

    def test_project_level_preserves_other_model_providers(self, tmp_path, monkeypatch):
        """Project-level cleanup removes only ``router-maestro``, not user-added providers."""
        _, cwd = _setup_codex_env(monkeypatch, tmp_path, level_choice="2", backup_yes=False)

        project_path = cwd / ".codex" / "config.toml"
        project_path.parent.mkdir(parents=True, exist_ok=True)
        seed = tomlkit.document()
        seed["model_provider"] = "router-maestro"  # stale top-level key
        providers = tomlkit.table()
        rm_table = tomlkit.table()
        rm_table["name"] = "Router Maestro"
        rm_table["base_url"] = "http://stale/v1"
        providers["router-maestro"] = rm_table
        other_table = tomlkit.table()
        other_table["name"] = "User Custom"
        other_table["base_url"] = "https://other.example.com/v1"
        providers["other"] = other_table
        seed["model_providers"] = providers
        with open(project_path, "w", encoding="utf-8") as f:
            f.write(tomlkit.dumps(seed))

        cli_config.codex_config(id_style=IdStyle.QUALIFIED)

        with open(project_path, "rb") as f:
            data = tomllib.load(f)
        assert data["model"] == "github-copilot/gpt-5.5"
        assert "model_provider" not in data
        assert "router-maestro" not in data["model_providers"]
        assert data["model_providers"]["other"]["name"] == "User Custom"
        assert data["model_catalog_json"].endswith("/.codex/router-maestro-models.json")


def test_claude_config_qualified_models_write_single_prefix_and_stable_url(
    tmp_path,
    monkeypatch,
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(cli_config.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(cli_config.Path, "cwd", classmethod(lambda cls: tmp_path))
    models = _qualified_server_models()
    monkeypatch.setattr(cc_base, "_fetch_and_display_models", lambda: models)
    monkeypatch.setattr(cc_base, "get_admin_client", lambda: _StubAdminClient())
    monkeypatch.setattr(cc_base, "get_current_context_api_key", lambda: "test-key")
    monkeypatch.setattr(
        cc_claude.ClaudeCodeConfig,
        "select_models",
        lambda self, catalog, **kwargs: [
            ModelSelection(slot="main", model=models[1], context_window=ContextWindowChoice.DEFAULT)
        ],
    )
    answers = iter(["1"])
    monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: next(answers))
    monkeypatch.setattr(cli_config.Confirm, "ask", lambda *a, **kw: False)

    cli_config.claude_code_config(id_style=IdStyle.QUALIFIED)

    data = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert data["env"]["ANTHROPIC_MODEL"] == "github-copilot/claude-opus-4.6"
    assert "ANTHROPIC_SMALL_FAST_MODEL" not in data["env"]
    assert data["env"]["ANTHROPIC_BASE_URL"].endswith("/api/anthropic")


def test_claude_config_adds_1m_suffix_to_any_selected_model(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(cli_config.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(cli_config.Path, "cwd", classmethod(lambda cls: tmp_path))
    model = {"provider": "github-copilot", "id": "gpt-5.6-sol", "name": "GPT 5.6 Sol"}
    monkeypatch.setattr(cc_base, "_fetch_and_display_models", lambda: [model])
    monkeypatch.setattr(cc_base, "get_admin_client", lambda: _StubAdminClient())
    monkeypatch.setattr(cc_base, "get_current_context_api_key", lambda: "test-key")
    monkeypatch.setattr(
        cc_claude.ClaudeCodeConfig,
        "select_models",
        lambda self, catalog, **kwargs: [
            ModelSelection(
                slot="main",
                model=model,
                context_window=ContextWindowChoice.CONTEXT_1M,
            )
        ],
    )
    answers = iter(["1"])
    monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: next(answers))
    monkeypatch.setattr(cli_config.Confirm, "ask", lambda *a, **kw: False)

    cli_config.claude_code_config(id_style=IdStyle.QUALIFIED)

    data = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert data["env"]["ANTHROPIC_MODEL"] == "github-copilot/gpt-5.6-sol[1m]"
    assert data["env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "1000000"


def test_gemini_config_qualified_model_preserves_public_id(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(cli_config.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(cli_config.Path, "cwd", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(
        cc_base,
        "_fetch_and_display_models",
        lambda: [_qualified_server_models()[2]],
    )
    monkeypatch.setattr(cc_base, "get_admin_client", lambda: _StubAdminClient())
    monkeypatch.setattr(cc_base, "get_current_context_api_key", lambda: "test-key")
    answers = iter(["1", "1"])
    monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: next(answers))
    monkeypatch.setattr(cli_config.Confirm, "ask", lambda *a, **kw: False)

    cli_config.gemini_cli_config(id_style=IdStyle.QUALIFIED)

    env = cli_config._parse_env_file(home / ".gemini" / ".env")
    assert env["GEMINI_MODEL"] == "github-copilot/gemini-2.5-pro"


class TestOfficialIdStyleEndToEnd:
    """End-to-end ``--id-style official`` behavior through the command functions.

    The existing integration tests above pin ``IdStyle.QUALIFIED`` and assert the
    provider-qualified output. These cover the OFFICIAL path: native models are
    converted to the vendor's spelling and non-native models stay qualified.
    """

    def test_codex_official_writes_unprefixed_gpt(self, tmp_path, monkeypatch):
        home, _ = _setup_codex_env(monkeypatch, tmp_path, level_choice="1", model_choice="1")

        cli_config.codex_config(id_style=IdStyle.OFFICIAL)

        with open(home / ".codex" / "config.toml", "rb") as f:
            data = tomllib.load(f)
        # gpt-5.5 is OpenAI-native → official id drops the provider prefix, keeps dots.
        assert data["model"] == "gpt-5.5"

    def test_codex_official_non_native_claude_stays_qualified(self, tmp_path, monkeypatch):
        # Select the Claude model (index 2) while configuring Codex (OpenAI-native).
        home, _ = _setup_codex_env(monkeypatch, tmp_path, level_choice="1", model_choice="2")

        cli_config.codex_config(id_style=IdStyle.OFFICIAL)

        with open(home / ".codex" / "config.toml", "rb") as f:
            data = tomllib.load(f)
        # Claude is not OpenAI-native → must NOT be converted; provider prefix kept.
        assert data["model"] == "github-copilot/claude-opus-4.6"

    def test_gemini_official_writes_unprefixed_gemini(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(cli_config.Path, "home", classmethod(lambda cls: home))
        monkeypatch.setattr(cli_config.Path, "cwd", classmethod(lambda cls: tmp_path))
        monkeypatch.setattr(
            cc_base,
            "_fetch_and_display_models",
            lambda: [_qualified_server_models()[2]],
        )
        monkeypatch.setattr(cc_base, "get_admin_client", lambda: _StubAdminClient())
        monkeypatch.setattr(cc_base, "get_current_context_api_key", lambda: "test-key")
        answers = iter(["1", "1"])
        monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: next(answers))
        monkeypatch.setattr(cli_config.Confirm, "ask", lambda *a, **kw: False)

        cli_config.gemini_cli_config(id_style=IdStyle.OFFICIAL)

        env = cli_config._parse_env_file(home / ".gemini" / ".env")
        # gemini-2.5-pro is Google-native → official id drops prefix, keeps dots.
        assert env["GEMINI_MODEL"] == "gemini-2.5-pro"

    def test_claude_official_converts_dots_to_dashes(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(cli_config.Path, "home", classmethod(lambda cls: home))
        monkeypatch.setattr(cli_config.Path, "cwd", classmethod(lambda cls: tmp_path))
        model = {
            "provider": "github-copilot",
            "id": "claude-opus-4.6",
            "name": "Claude Opus 4.6",
        }
        monkeypatch.setattr(cc_base, "_fetch_and_display_models", lambda: [model])
        monkeypatch.setattr(cc_base, "get_admin_client", lambda: _StubAdminClient())
        monkeypatch.setattr(cc_base, "get_current_context_api_key", lambda: "test-key")
        monkeypatch.setattr(
            cc_claude.ClaudeCodeConfig,
            "select_models",
            lambda self, catalog, **kwargs: [ModelSelection(slot="main", model=model)],
        )
        answers = iter(["1"])
        monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: next(answers))
        monkeypatch.setattr(cli_config.Confirm, "ask", lambda *a, **kw: False)

        cli_config.claude_code_config(id_style=IdStyle.OFFICIAL)

        data = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
        assert data["env"]["ANTHROPIC_MODEL"] == "claude-opus-4-6"
        assert "ANTHROPIC_SMALL_FAST_MODEL" not in data["env"]

    @pytest.mark.parametrize(
        ("id_style", "expected"),
        [
            (IdStyle.OFFICIAL, "github-copilot/gpt-5.6-sol[1m]"),
            (IdStyle.BARE, "gpt-5.6-sol[1m]"),
        ],
    )
    def test_claude_non_native_model_context_suffix_respects_id_style(
        self,
        tmp_path,
        monkeypatch,
        id_style,
        expected,
    ):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(cli_config.Path, "home", classmethod(lambda cls: home))
        monkeypatch.setattr(cli_config.Path, "cwd", classmethod(lambda cls: tmp_path))
        model = {"provider": "github-copilot", "id": "gpt-5.6-sol", "name": "GPT"}
        monkeypatch.setattr(cc_base, "_fetch_and_display_models", lambda: [model])
        monkeypatch.setattr(cc_base, "get_admin_client", lambda: _StubAdminClient())
        monkeypatch.setattr(cc_base, "get_current_context_api_key", lambda: "test-key")
        monkeypatch.setattr(
            cc_claude.ClaudeCodeConfig,
            "select_models",
            lambda self, catalog, **kwargs: [
                ModelSelection(
                    slot="main",
                    model=model,
                    context_window=ContextWindowChoice.CONTEXT_1M,
                )
            ],
        )
        answers = iter(["1"])
        monkeypatch.setattr(cli_config.Prompt, "ask", lambda *a, **kw: next(answers))
        monkeypatch.setattr(cli_config.Confirm, "ask", lambda *a, **kw: False)

        cli_config.claude_code_config(id_style=id_style)

        data = json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
        assert data["env"]["ANTHROPIC_MODEL"] == expected

    def test_codex_interactive_bare_style_removes_non_native_provider_prefix(
        self, tmp_path, monkeypatch
    ):
        home, _ = _setup_codex_env(
            monkeypatch,
            tmp_path,
            level_choice="1",
            model_choice="2",
            prefix_choice="no",
        )

        cli_config.codex_config(id_style=None)

        with open(home / ".codex" / "config.toml", "rb") as f:
            data = tomllib.load(f)
        assert data["model"] == "claude-opus-4.6"


@pytest.mark.parametrize("existing", [True, False])
def test_codex_native_web_search_is_opt_in_user_setting(tmp_path, monkeypatch, existing):
    home, _ = _setup_codex_env(monkeypatch, tmp_path, level_choice="1", update_catalog=False)
    target = home / ".codex" / "config.toml"
    if existing:
        target.parent.mkdir(parents=True)
        target.write_text(
            'web_search = "disabled"\n[features]\nother_feature = true\n'
            '[model_providers.extra]\nname = "Extra"\n'
        )
    cli_config.codex_config(id_style=IdStyle.QUALIFIED, web_search=True)
    cfg = tomllib.loads(target.read_text())
    assert cfg["web_search"] == "live"
    assert cfg["features"]["standalone_web_search"] is True
    provider = cfg["model_providers"]["router-maestro"]
    assert provider["supports_standalone_web_search"] is True
    assert provider["wire_api"] == "responses"
    if existing:
        assert cfg["features"]["other_feature"] is True
        assert cfg["model_providers"]["extra"]["name"] == "Extra"
    for mode in (None, False):
        monkeypatch.setattr(cli_config.Prompt, "ask", lambda *args, **kwargs: "1")
        cli_config.codex_config(id_style=IdStyle.QUALIFIED, web_search=mode)
        cfg = tomllib.loads(target.read_text())
        assert cfg["web_search"] == ("live" if mode is None else "disabled")
        assert cfg["features"].get("standalone_web_search", False) is (mode is None)
        assert cfg["model_providers"]["router-maestro"]["supports_standalone_web_search"] is (
            mode is None
        )


def test_codex_search_cannot_be_enabled_at_project_scope(tmp_path, monkeypatch):
    from typer import BadParameter

    home, cwd = _setup_codex_env(monkeypatch, tmp_path, level_choice="2")
    with pytest.raises(BadParameter, match="user scope"):
        cli_config.codex_config(id_style=IdStyle.QUALIFIED, web_search=True)
    for folder in (home, cwd):
        assert not (folder / ".codex" / "config.toml").exists()
