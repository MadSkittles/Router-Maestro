"""Antigravity CLI (`agy`) environment-variable display and shell-profile installation."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

import typer
from rich.panel import Panel
from rich.prompt import Confirm
from rich.text import Text

from router_maestro.cli.client_configs.base import (
    ClientConfig,
    GenerateContext,
    IdStyle,
    console,
)
from router_maestro.cli.client_configs.model_id import (
    ModelFamily,
    detect_family,
    to_gemini_official,
)
from router_maestro.config.server import get_current_context_api_key
from router_maestro.config.settings import write_text_owner_only

_BLOCK_START = "# >>> router-maestro antigravity >>>"
_BLOCK_END = "# <<< router-maestro antigravity <<<"
_KEY_PLACEHOLDER = "your-router-maestro-key"


class ShellKind(StrEnum):
    """Supported shell syntaxes for Antigravity environment variables."""

    ZSH = "zsh"
    BASH = "bash"
    FISH = "fish"
    POWERSHELL = "powershell"
    POSIX = "sh"


@dataclass(frozen=True)
class ShellProfile:
    """Resolved shell syntax, target profile path, and reload command."""

    shell: ShellKind
    path: Path
    display_path: str
    reload_command: str


def detect_shell_profile(
    shell: ShellKind | None = None,
    *,
    environment: Mapping[str, str] | None = None,
    home: Path | None = None,
    platform: str | None = None,
) -> ShellProfile:
    """Detect the user's shell and return the corresponding profile file."""
    env = os.environ if environment is None else environment
    resolved_home = (home or Path.home()).expanduser()
    plat = sys.platform if platform is None else platform

    resolved_shell = shell
    if resolved_shell is None:
        raw_shell = (env.get("SHELL") or "").strip()
        shell_name = Path(raw_shell).name.casefold() if raw_shell else ""
        if shell_name == "zsh":
            resolved_shell = ShellKind.ZSH
        elif shell_name == "bash":
            resolved_shell = ShellKind.BASH
        elif shell_name == "fish":
            resolved_shell = ShellKind.FISH
        elif shell_name in {"pwsh", "pwsh.exe", "powershell", "powershell.exe"}:
            resolved_shell = ShellKind.POWERSHELL
        elif shell_name in {"sh", "dash", "ksh"}:
            resolved_shell = ShellKind.POSIX
        elif plat == "win32" or env.get("PSModulePath"):
            resolved_shell = ShellKind.POWERSHELL
        elif plat == "darwin":
            resolved_shell = ShellKind.ZSH
        else:
            resolved_shell = ShellKind.POSIX

    if resolved_shell is ShellKind.ZSH:
        zdotdir = env.get("ZDOTDIR", "").strip()
        if zdotdir:
            display = f"{zdotdir.rstrip('/')}/.zshrc"
            path = Path(zdotdir).expanduser() / ".zshrc"
        else:
            display = "~/.zshrc"
            path = resolved_home / ".zshrc"
        return ShellProfile(
            shell=ShellKind.ZSH,
            path=path,
            display_path=display,
            reload_command=f"source {display}",
        )

    if resolved_shell is ShellKind.BASH:
        if plat == "darwin":
            bash_profile = resolved_home / ".bash_profile"
            bashrc = resolved_home / ".bashrc"
            if bashrc.exists() and not bash_profile.exists():
                display, path = "~/.bashrc", bashrc
            else:
                display, path = "~/.bash_profile", bash_profile
        else:
            display, path = "~/.bashrc", resolved_home / ".bashrc"
        return ShellProfile(
            shell=ShellKind.BASH,
            path=path,
            display_path=display,
            reload_command=f"source {display}",
        )

    if resolved_shell is ShellKind.FISH:
        xdg = env.get("XDG_CONFIG_HOME", "").strip()
        if xdg:
            display = f"{xdg.rstrip('/')}/fish/config.fish"
            path = Path(xdg).expanduser() / "fish" / "config.fish"
        else:
            display = "~/.config/fish/config.fish"
            path = resolved_home / ".config" / "fish" / "config.fish"
        return ShellProfile(
            shell=ShellKind.FISH,
            path=path,
            display_path=display,
            reload_command=f"source {display}",
        )

    if resolved_shell is ShellKind.POWERSHELL:
        if plat == "win32":
            pwsh_dir = resolved_home / "Documents" / "PowerShell"
            win_ps_dir = resolved_home / "Documents" / "WindowsPowerShell"
            if win_ps_dir.exists() and not pwsh_dir.exists():
                display = "~/Documents/WindowsPowerShell/Microsoft.PowerShell_profile.ps1"
                path = win_ps_dir / "Microsoft.PowerShell_profile.ps1"
            else:
                display = "~/Documents/PowerShell/Microsoft.PowerShell_profile.ps1"
                path = pwsh_dir / "Microsoft.PowerShell_profile.ps1"
        else:
            xdg = env.get("XDG_CONFIG_HOME", "").strip()
            if xdg:
                display = f"{xdg.rstrip('/')}/powershell/Microsoft.PowerShell_profile.ps1"
                path = Path(xdg).expanduser() / "powershell" / "Microsoft.PowerShell_profile.ps1"
            else:
                display = "~/.config/powershell/Microsoft.PowerShell_profile.ps1"
                path = resolved_home / ".config" / "powershell" / "Microsoft.PowerShell_profile.ps1"
        return ShellProfile(
            shell=ShellKind.POWERSHELL,
            path=path,
            display_path=display,
            reload_command=". $PROFILE",
        )

    return ShellProfile(
        shell=ShellKind.POSIX,
        path=resolved_home / ".profile",
        display_path="~/.profile",
        reload_command=". ~/.profile",
    )


def _validate_single_line(name: str, value: str) -> None:
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} must not contain newline characters")


def _quote_posix(value: str) -> str:
    if any(char in value for char in ('"', "$", "`", "\\")):
        return "'" + value.replace("'", "'\"'\"'") + "'"
    return f'"{value}"'


def _quote_fish(value: str) -> str:
    if any(char in value for char in ('"', "$", "\\")):
        escaped = value.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{escaped}'"
    return f'"{value}"'


def _quote_powershell(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def render_antigravity_env(
    shell: ShellKind,
    *,
    endpoint: str,
    api_key: str | None,
    redact: bool = False,
) -> str:
    """Render shell statements exporting ``GOOGLE_GEMINI_BASE_URL`` and ``GEMINI_API_KEY``."""
    cleaned_endpoint = endpoint.rstrip("/")
    _validate_single_line("Endpoint", cleaned_endpoint)
    gemini_url = f"{cleaned_endpoint}/api/gemini"

    raw_key = api_key if isinstance(api_key, str) and api_key else None
    if raw_key is not None:
        _validate_single_line("API key", raw_key)

    key_value = ("********" if redact else raw_key) if raw_key is not None else None

    if shell is ShellKind.FISH:
        url_line = f"set -gx GOOGLE_GEMINI_BASE_URL {_quote_fish(gemini_url)}"
        key_line = (
            f"set -gx GEMINI_API_KEY {_quote_fish(key_value)}"
            if key_value is not None
            else f"set -gx GEMINI_API_KEY {_quote_fish(_KEY_PLACEHOLDER)}"
        )
        return f"{url_line}\n{key_line}\n"

    if shell is ShellKind.POWERSHELL:
        url_line = f"$env:GOOGLE_GEMINI_BASE_URL = {_quote_powershell(gemini_url)}"
        key_line = (
            f"$env:GEMINI_API_KEY = {_quote_powershell(key_value)}"
            if key_value is not None
            else f"$env:GEMINI_API_KEY = {_quote_powershell(_KEY_PLACEHOLDER)}"
        )
        return f"{url_line}\n{key_line}\n"

    url_line = f"export GOOGLE_GEMINI_BASE_URL={_quote_posix(gemini_url)}"
    key_line = (
        f"export GEMINI_API_KEY={_quote_posix(key_value)}"
        if key_value is not None
        else f'export GEMINI_API_KEY="${{ROUTER_MAESTRO_API_KEY:-{_KEY_PLACEHOLDER}}}"'
    )
    return f"{url_line}\n{key_line}\n"


def upsert_shell_env_block(path: Path, snippet: str) -> tuple[bool, Path | None]:
    """Insert or replace the managed Antigravity env block in ``path``.

    Returns ``(changed, backup_path)``. Existing files are backed up before
    modification, and writes are atomic with owner-only (``0600``) permissions.
    """
    block_lines = [_BLOCK_START, *snippet.strip().splitlines(), _BLOCK_END]
    existing_text = path.read_text(encoding="utf-8") if path.exists() else ""

    if existing_text:
        lines = existing_text.splitlines()
        starts = [index for index, line in enumerate(lines) if line.strip() == _BLOCK_START]
        ends = [index for index, line in enumerate(lines) if line.strip() == _BLOCK_END]
        if len(starts) != len(ends) or len(starts) > 1 or (starts and starts[0] >= ends[0]):
            raise ValueError(
                f"Malformed router-maestro antigravity block in {path}; "
                "fix or remove the marker lines manually."
            )
        if starts:
            updated_lines = [*lines[: starts[0]], *block_lines, *lines[ends[0] + 1 :]]
            new_text = "\n".join(updated_lines) + "\n"
        else:
            prefix = existing_text.rstrip("\r\n")
            new_text = f"{prefix}\n\n" + "\n".join(block_lines) + "\n"
    else:
        new_text = "\n".join(block_lines) + "\n"

    if path.exists() and new_text == existing_text:
        return False, None

    backup_path: Path | None = None
    if path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = path.with_name(f"{path.name}.backup.{timestamp}")
        shutil.copy2(path, backup_path)

    write_text_owner_only(path, new_text)
    return True, backup_path


def get_antigravity_paths() -> dict[str, Path]:
    """Return the detected user shell profile target for Antigravity CLI."""
    return {"user": detect_shell_profile().path}


class AntigravityConfig(ClientConfig):
    """Display or install shell environment variables for Antigravity CLI (``agy``)."""

    key = "antigravity"
    display_name = "Antigravity CLI"
    description = "Show or install environment variables for Antigravity CLI (agy)"

    def paths(self) -> dict[str, Path]:
        return get_antigravity_paths()

    def level_menu(self) -> tuple[str, str]:
        profile = detect_shell_profile()
        return (
            f"User-level ({profile.display_path})",
            "Project-level is not supported by Antigravity CLI",
        )

    def is_native_family(self, bare_id: str) -> bool:
        return detect_family(bare_id) is ModelFamily.GOOGLE

    def to_official_id(self, bare_id: str) -> str:
        return to_gemini_official(bare_id)

    def write(
        self, *, level: str, path: Path, models: dict[str, str], ctx: GenerateContext
    ) -> None:
        del models
        if level != "user":
            raise ValueError("Antigravity CLI supports user-level configuration only")
        shell = ctx.extras.get("shell")
        resolved_shell = shell if isinstance(shell, ShellKind) else detect_shell_profile().shell
        api_key = ctx.api_key if ctx.endpoint is not None else get_current_context_api_key()
        snippet = render_antigravity_env(
            resolved_shell,
            endpoint=self._base_url_for(ctx),
            api_key=api_key,
            redact=ctx.extras.get("preview_only") is True,
        )
        if ctx.extras.get("preview_only") is True:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(snippet, encoding="utf-8")
            return
        upsert_shell_env_block(path, snippet)

    def render_success(
        self, *, level: str, path: Path, models: dict[str, str], ctx: GenerateContext
    ) -> None:
        del level, models, ctx
        console.print(
            Panel(f"[green]Updated {path}[/green]", title="Success", border_style="green")
        )

    def generate(
        self, *, id_style: IdStyle | None = None, user_options: dict | None = None
    ) -> None:
        del id_style
        options = user_options or {}
        shell_override = options.get("shell")
        apply_option = options.get("apply")

        try:
            endpoint = self._base_url()
            api_key = get_current_context_api_key()
            profile = detect_shell_profile(shell=shell_override)
            display_snippet = render_antigravity_env(
                profile.shell,
                endpoint=endpoint,
                api_key=api_key,
                redact=True,
            ).rstrip("\n")
            write_snippet = render_antigravity_env(
                profile.shell,
                endpoint=endpoint,
                api_key=api_key,
                redact=False,
            )
        except (OSError, ValueError) as error:
            console.print(Text(str(error), style="red"))
            raise typer.Exit(1) from error

        key_note = (
            "[dim]GEMINI_API_KEY above is masked; auto-insert writes the active context's "
            "Router-Maestro API key.[/dim]\n\n"
            if api_key
            else "[yellow]No API key is set on the active context; set GEMINI_API_KEY to your "
            "Router-Maestro API key.[/yellow]\n\n"
        )
        console.print(
            Panel(
                f"Shell: {profile.shell.value}\n"
                f"Profile: {profile.display_path}\n\n"
                f"{display_snippet}\n\n"
                f"{key_note}"
                '[dim]Note: Antigravity CLI also requires "modelProvider": "gemini" in '
                "~/.gemini/antigravity-cli/settings.json (not modified here).[/dim]",
                title="Antigravity CLI Environment",
                border_style="cyan",
            )
        )

        if apply_option is None:
            should_write = Confirm.ask(
                f"Automatically add these environment variables to {profile.display_path}?",
                default=True,
            )
        else:
            should_write = bool(apply_option)

        if not should_write:
            console.print(
                "[dim]No files modified. Add the environment variables above to your shell "
                "profile manually.[/dim]"
            )
            return

        try:
            changed, backup_path = upsert_shell_env_block(profile.path, write_snippet)
        except (OSError, ValueError) as error:
            console.print(Text(str(error), style="red"))
            raise typer.Exit(1) from error

        lines = [
            (
                f"[green]Updated {profile.path}[/green]"
                if changed
                else f"[green]{profile.path} is already up to date[/green]"
            )
        ]
        if backup_path is not None:
            lines.append(f"Backup: {backup_path}")
        lines.extend(
            [
                "",
                "[dim]Reload your shell (or open a new terminal):[/dim]",
                f"  {profile.reload_command}",
                "",
                "[dim]Then run Antigravity CLI:[/dim]",
                "  agy",
            ]
        )
        console.print(Panel("\n".join(lines), title="Success", border_style="green"))


__all__ = [
    "AntigravityConfig",
    "ShellKind",
    "ShellProfile",
    "detect_shell_profile",
    "get_antigravity_paths",
    "render_antigravity_env",
    "upsert_shell_env_block",
]
