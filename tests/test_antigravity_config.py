"""Tests for Antigravity CLI (`agy`) environment-variable display and shell installation."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from router_maestro.cli.client_configs import antigravity as cc_agy
from router_maestro.cli.client_configs import base as cc_base
from router_maestro.cli.client_configs import get_client, list_clients
from router_maestro.cli.client_configs.antigravity import (
    AntigravityConfig,
    ShellKind,
    detect_shell_profile,
    render_antigravity_env,
    upsert_shell_env_block,
)
from router_maestro.cli.main import app


def test_antigravity_client_is_registered() -> None:
    assert get_client("antigravity") is AntigravityConfig
    assert [client.key for client in list_clients()] == [
        "claude-code",
        "codex",
        "antigravity",
        "dsh",
    ]


def test_detect_shell_profile_resolves_common_shells(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()

    zsh = detect_shell_profile(environment={"SHELL": "/bin/zsh"}, home=home, platform="darwin")
    assert zsh.shell is ShellKind.ZSH
    assert zsh.path == home / ".zshrc"
    assert zsh.display_path == "~/.zshrc"
    assert zsh.reload_command == "source ~/.zshrc"

    zdotdir = tmp_path / "zdot"
    zsh_custom = detect_shell_profile(
        environment={"SHELL": "/bin/zsh", "ZDOTDIR": str(zdotdir)},
        home=home,
        platform="darwin",
    )
    assert zsh_custom.path == zdotdir / ".zshrc"

    bash_linux = detect_shell_profile(
        environment={"SHELL": "/usr/bin/bash"}, home=home, platform="linux"
    )
    assert bash_linux.shell is ShellKind.BASH
    assert bash_linux.path == home / ".bashrc"

    bash_mac = detect_shell_profile(
        environment={"SHELL": "/bin/bash"}, home=home, platform="darwin"
    )
    assert bash_mac.path == home / ".bash_profile"

    fish = detect_shell_profile(
        environment={"SHELL": "/opt/homebrew/bin/fish"}, home=home, platform="darwin"
    )
    assert fish.shell is ShellKind.FISH
    assert fish.path == home / ".config" / "fish" / "config.fish"

    xdg_cfg = tmp_path / "xdg"
    fish_xdg = detect_shell_profile(
        environment={"SHELL": "/usr/bin/fish", "XDG_CONFIG_HOME": str(xdg_cfg)},
        home=home,
        platform="linux",
    )
    assert fish_xdg.path == xdg_cfg / "fish" / "config.fish"

    pwsh_win = detect_shell_profile(environment={}, home=home, platform="win32")
    assert pwsh_win.shell is ShellKind.POWERSHELL
    assert pwsh_win.path == home / "Documents" / "PowerShell" / "Microsoft.PowerShell_profile.ps1"
    assert pwsh_win.reload_command == ". $PROFILE"

    posix = detect_shell_profile(environment={"SHELL": "/bin/sh"}, home=home, platform="linux")
    assert posix.shell is ShellKind.POSIX
    assert posix.path == home / ".profile"


@pytest.mark.parametrize(
    ("shell", "expected_url", "expected_key"),
    [
        (
            ShellKind.ZSH,
            'export GOOGLE_GEMINI_BASE_URL="https://router.example/api/gemini"',
            'export GEMINI_API_KEY="sk-rm-secret"',
        ),
        (
            ShellKind.BASH,
            'export GOOGLE_GEMINI_BASE_URL="https://router.example/api/gemini"',
            'export GEMINI_API_KEY="sk-rm-secret"',
        ),
        (
            ShellKind.FISH,
            'set -gx GOOGLE_GEMINI_BASE_URL "https://router.example/api/gemini"',
            'set -gx GEMINI_API_KEY "sk-rm-secret"',
        ),
        (
            ShellKind.POWERSHELL,
            "$env:GOOGLE_GEMINI_BASE_URL = 'https://router.example/api/gemini'",
            "$env:GEMINI_API_KEY = 'sk-rm-secret'",
        ),
    ],
)
def test_render_antigravity_env_formats_each_shell_and_supports_redaction(
    shell: ShellKind, expected_url: str, expected_key: str
) -> None:
    rendered = render_antigravity_env(
        shell,
        endpoint="https://router.example/",
        api_key="sk-rm-secret",
        redact=False,
    )
    assert rendered.splitlines() == [expected_url, expected_key]

    redacted = render_antigravity_env(
        shell,
        endpoint="https://router.example/",
        api_key="sk-rm-secret",
        redact=True,
    )
    assert "sk-rm-secret" not in redacted
    assert "********" in redacted


def test_render_antigravity_env_safely_quotes_special_chars_and_rejects_newlines() -> None:
    posix = render_antigravity_env(
        ShellKind.ZSH,
        endpoint="https://router.example",
        api_key='sk-$test"quote`tick',
    )
    assert "export GEMINI_API_KEY='sk-$test\"quote`tick'" in posix

    fish = render_antigravity_env(
        ShellKind.FISH,
        endpoint="https://router.example",
        api_key="sk-$test'quote",
    )
    assert "set -gx GEMINI_API_KEY 'sk-$test\\'quote'" in fish

    ps = render_antigravity_env(
        ShellKind.POWERSHELL,
        endpoint="https://router.example",
        api_key="sk-it's-secret",
    )
    assert "$env:GEMINI_API_KEY = 'sk-it''s-secret'" in ps

    with pytest.raises(ValueError, match="newline"):
        render_antigravity_env(
            ShellKind.ZSH,
            endpoint="https://router.example\necho pwned",
            api_key="sk-rm-secret",
        )


def test_upsert_shell_env_block_is_idempotent_and_backs_up_existing_file(tmp_path: Path) -> None:
    profile = tmp_path / ".zshrc"
    original = 'export PATH="$HOME/.local/bin:$PATH"\n'
    profile.write_text(original, encoding="utf-8")

    first_snippet = render_antigravity_env(
        ShellKind.ZSH, endpoint="http://localhost:8080", api_key="sk-rm-first"
    )
    with patch("os.umask", return_value=0):
        changed, backup = upsert_shell_env_block(profile, first_snippet)
    assert changed is True
    assert backup is not None and backup.read_text(encoding="utf-8") == original
    if hasattr(os, "fchmod"):
        assert profile.stat().st_mode & 0o777 == 0o600
    text = profile.read_text(encoding="utf-8")
    assert text.startswith(original)
    assert 'export GOOGLE_GEMINI_BASE_URL="http://localhost:8080/api/gemini"' in text
    assert 'export GEMINI_API_KEY="sk-rm-first"' in text

    # Same snippet is a no-op with no extra backup.
    changed_again, backup_again = upsert_shell_env_block(profile, first_snippet)
    assert changed_again is False
    assert backup_again is None

    # Switching context replaces the managed block in place without duplicating it.
    second_snippet = render_antigravity_env(
        ShellKind.ZSH, endpoint="https://hk.example", api_key="sk-rm-second"
    )
    changed_update, backup_update = upsert_shell_env_block(profile, second_snippet)
    assert changed_update is True
    assert backup_update is not None
    updated = profile.read_text(encoding="utf-8")
    assert updated.count("# >>> router-maestro antigravity >>>") == 1
    assert updated.count("# <<< router-maestro antigravity <<<") == 1
    assert updated.startswith(original)
    assert "sk-rm-first" not in updated
    assert 'export GOOGLE_GEMINI_BASE_URL="https://hk.example/api/gemini"' in updated
    assert 'export GEMINI_API_KEY="sk-rm-second"' in updated


def test_upsert_shell_env_block_rejects_malformed_markers(tmp_path: Path) -> None:
    profile = tmp_path / ".zshrc"
    broken = "# >>> router-maestro antigravity >>>\nexport FOO=bar\n"
    profile.write_text(broken, encoding="utf-8")

    with pytest.raises(ValueError, match="Malformed"):
        upsert_shell_env_block(profile, 'export GEMINI_API_KEY="sk-rm"\n')

    assert profile.read_text(encoding="utf-8") == broken
    assert not list(tmp_path.glob("*.backup.*"))


def _patch_cli_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    shell_env: str = "/bin/zsh",
    confirm: bool = True,
) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("SHELL", shell_env)
    monkeypatch.delenv("ZDOTDIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(
        cc_base,
        "get_admin_client",
        lambda: type("AdminClient", (), {"endpoint": "https://router.example"})(),
    )
    monkeypatch.setattr(cc_agy, "get_current_context_api_key", lambda: "sk-rm-secret")
    monkeypatch.setattr(cc_agy.Confirm, "ask", lambda *args, **kwargs: confirm)
    return home


def test_antigravity_cli_declined_insert_only_displays_masked_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _patch_cli_env(monkeypatch, tmp_path, confirm=False)

    runner = CliRunner()
    result = runner.invoke(app, ["config", "antigravity"])

    assert result.exit_code == 0, result.output
    assert 'export GOOGLE_GEMINI_BASE_URL="https://router.example/api/gemini"' in result.output
    assert 'export GEMINI_API_KEY="********"' in result.output
    assert "sk-rm-secret" not in result.output
    assert "No files modified" in result.output
    assert not (home / ".zshrc").exists()
    assert not (home / ".gemini").exists()


def test_antigravity_cli_confirmed_insert_writes_shell_profile_without_touching_settings_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _patch_cli_env(monkeypatch, tmp_path, shell_env="/bin/zsh", confirm=True)
    zshrc = home / ".zshrc"
    zshrc.write_text("# user shell\n", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(app, ["config", "antigravity"])

    assert result.exit_code == 0, result.output
    assert "sk-rm-secret" not in result.output
    assert "source ~/.zshrc" in result.output
    written = zshrc.read_text(encoding="utf-8")
    assert written.startswith("# user shell\n")
    assert 'export GOOGLE_GEMINI_BASE_URL="https://router.example/api/gemini"' in written
    assert 'export GEMINI_API_KEY="sk-rm-secret"' in written
    assert not (home / ".gemini" / "antigravity-cli" / "settings.json").exists()
    assert not (home / ".gemini" / ".env").exists()


def test_antigravity_cli_supports_non_interactive_flags_and_removes_gemini_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _patch_cli_env(monkeypatch, tmp_path, shell_env="/bin/zsh", confirm=False)

    def fail_if_prompted(*args, **kwargs):
        raise AssertionError("Confirm.ask must not run when --apply/--no-apply is passed")

    monkeypatch.setattr(cc_agy.Confirm, "ask", fail_if_prompted)
    runner = CliRunner()

    preview = runner.invoke(app, ["config", "antigravity", "--shell", "fish", "--no-apply"])
    assert preview.exit_code == 0, preview.output
    assert 'set -gx GOOGLE_GEMINI_BASE_URL "https://router.example/api/gemini"' in preview.output
    assert not (home / ".config" / "fish" / "config.fish").exists()

    applied = runner.invoke(app, ["config", "antigravity", "--shell", "fish", "--apply"])
    assert applied.exit_code == 0, applied.output
    fish_cfg = home / ".config" / "fish" / "config.fish"
    assert fish_cfg.exists()
    assert 'set -gx GEMINI_API_KEY "sk-rm-secret"' in fish_cfg.read_text(encoding="utf-8")

    removed = runner.invoke(app, ["config", "gemini"])
    assert removed.exit_code != 0
