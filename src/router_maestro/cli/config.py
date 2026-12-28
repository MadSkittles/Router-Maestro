"""`router-maestro config` — generate config files for external CLI clients.

The per-client generation logic lives in :mod:`router_maestro.cli.client_configs`.
This module is the Typer surface: the command bindings, the interactive tool
picker, and a small back-compat re-export block.
"""

from pathlib import Path
from typing import Annotated

import typer
from rich.prompt import Confirm, Prompt

from router_maestro.cli.client_configs import IdStyle, get_client, list_clients
from router_maestro.cli.client_configs.antigravity import ShellKind
from router_maestro.cli.client_configs.base import console
from router_maestro.cli.client_configs.dsh_search import DshFetchMode, DshSearchMode

app = typer.Typer(invoke_without_command=True)

_ID_STYLE_OPT = typer.Option(
    "--id-style",
    help=(
        "Model id spelling: 'qualified' writes provider/model; 'bare' removes only "
        "the provider/ prefix; 'official' keeps the legacy native-vendor spelling "
        "conversion. Omit this option to choose whether to retain the provider prefix "
        "as the final interactive step. Bare IDs are ambiguous when providers share an ID."
    ),
)


@app.callback(invoke_without_command=True)
def config_callback(ctx: typer.Context) -> None:
    """Generate configuration for CLI tools (interactive selection if not specified)."""
    if ctx.invoked_subcommand is not None:
        return

    # Interactive selection
    console.print("\n[bold]Available CLI tools:[/bold]")
    clients = list_clients()
    for i, client in enumerate(clients, 1):
        console.print(f"  {i}. {client.display_name} - {client.description}")

    console.print()
    choice = Prompt.ask(
        "Select tool to configure",
        choices=[str(i) for i in range(1, len(clients) + 1)],
        default="1",
    )

    idx = int(choice) - 1
    clients[idx]().generate()


@app.command(name="claude-code")
def claude_code_config(id_style: Annotated[IdStyle | None, _ID_STYLE_OPT] = None) -> None:
    """Generate Claude Code CLI settings.json for router-maestro."""
    get_client("claude-code")().generate(id_style=id_style)


@app.command(name="codex")
def codex_config(
    id_style: Annotated[IdStyle | None, _ID_STYLE_OPT] = None,
    web_search: Annotated[
        bool | None,
        typer.Option(
            "--web-search/--no-web-search",
            help="Enable native live search or disable web search in user-level Codex settings.",
        ),
    ] = None,
) -> None:
    """Generate OpenAI Codex CLI config.toml for router-maestro."""
    options = {"standalone_web_search": web_search} if web_search is not None else None
    get_client("codex")().generate(id_style=id_style, user_options=options)


@app.command(name="antigravity")
def antigravity_config(
    shell: Annotated[
        ShellKind | None,
        typer.Option(
            "--shell",
            help="Target shell format (auto-detected from SHELL when omitted).",
        ),
    ] = None,
    apply: Annotated[
        bool | None,
        typer.Option(
            "--apply/--no-apply",
            help="Insert into the detected shell profile without prompting, or display only.",
        ),
    ] = None,
) -> None:
    """Show or install environment variables for Antigravity CLI (agy)."""
    get_client("antigravity")().generate(user_options={"shell": shell, "apply": apply})


@app.command(name="dsh")
def dsh_config(
    id_style: Annotated[IdStyle | None, _ID_STYLE_OPT] = None,
    web_search: Annotated[
        DshSearchMode | None,
        typer.Option("--web-search", help="Configure only DSH search in the shared home patch."),
    ] = None,
    search_model: Annotated[
        str | None,
        typer.Option("--search-model", help="Qualified model for Messages search."),
    ] = None,
    web_fetch: Annotated[
        DshFetchMode,
        typer.Option("--web-fetch", help="Keep the current fetcher, read locally or use RM."),
    ] = DshFetchMode.KEEP,
    preview: Annotated[
        bool, typer.Option("--preview", help="Show the search patch without writing files.")
    ] = False,
) -> None:
    """Configure DSH search or generate the legacy model catalog."""
    if web_search is None and (search_model or web_fetch != DshFetchMode.KEEP or preview):
        raise typer.BadParameter("Select --web-search messages or --web-search standalone.")
    if id_style is not None and web_search is not None:
        raise typer.BadParameter("--id-style applies only to the legacy model catalog.")
    if search_model is not None and web_search != DshSearchMode.MESSAGES:
        raise typer.BadParameter("--search-model requires --web-search messages.")
    options = None
    if web_search is not None:
        options = {
            "mode": web_search,
            "model": search_model,
            "fetch": web_fetch,
            "preview": preview,
        }
    get_client("dsh")().generate(id_style=id_style, user_options=options)


# --- back-compat re-exports -------------------------------------------------
# Keep the private helpers that tests/external callers import from this module
# resolvable after the split into ``client_configs``. ``Prompt``/``Confirm``/
# ``Path`` are re-imported above so ``config.Prompt.ask`` etc. still name the
# shared class objects the client modules use (class-attribute monkeypatch
# seams keep working unchanged).
from router_maestro.cli.client_configs.base import (  # noqa: E402
    _bare_upstream_model_id,
    _display_models,
    _fetch_and_display_models,
    _fetch_models,
    _model_key,
    _select_model,
    _select_model_dict,
)
from router_maestro.cli.client_configs.claude_code import (  # noqa: E402
    _catalog_has_claude_model,
    _context_from_existing_value,
    _prompt_endpoint_mode,
    _with_context_suffix,
)

__all__ = [
    "Confirm",
    "Path",
    "Prompt",
    "_bare_upstream_model_id",
    "_display_models",
    "_fetch_and_display_models",
    "_fetch_models",
    "_catalog_has_claude_model",
    "_context_from_existing_value",
    "_model_key",
    "_prompt_endpoint_mode",
    "_select_model",
    "_select_model_dict",
    "_with_context_suffix",
    "antigravity_config",
    "app",
    "claude_code_config",
    "codex_config",
    "config_callback",
    "console",
    "dsh_config",
]
