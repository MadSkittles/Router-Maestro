"""Generate the DSH home patch shared by CLI and desktop profiles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from io import StringIO
from pathlib import Path
from textwrap import indent
from urllib.parse import urlsplit

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import YAMLError
from ruamel.yaml.tokens import BlockEntryToken, DocumentEndToken

from router_maestro.cli.client_configs.base import _model_key, _model_operation_support
from router_maestro.config.priorities import SearchProviderInfo
from router_maestro.config.settings import write_text_owner_only


class DshSearchMode(StrEnum):
    STANDALONE = "standalone"
    MESSAGES = "messages"


class DshFetchMode(StrEnum):
    KEEP = "keep"
    HTTP = "http"
    PROVIDER = "provider"


def check_search_backend(
    selected: str, providers: list[SearchProviderInfo], fetch: DshFetchMode
) -> SearchProviderInfo:
    provider = next((item for item in providers if item.id == selected), None)
    if provider is None:
        raise ValueError("Choose a connected web search provider on the server first.")
    if fetch == DshFetchMode.PROVIDER and not provider.supports_fetch:
        raise ValueError("The selected search provider cannot fetch pages. Choose local HTTP.")
    return provider


def dsh_search_path(home: Path, environment: Mapping[str, str]) -> Path:
    override = environment.get("DSH_HOME", "")
    directory = Path(override).expanduser().resolve() if override.strip() else home / ".dsh"
    return directory / "cordis.patch.yml"


def messages_search_models(models: list[dict]) -> list[str]:
    """Use explicit search support when advertised. Older servers only exposed Messages."""
    supported = []
    legacy = []
    for model in models:
        if (
            model.get("virtual")
            or not isinstance(model.get("provider"), str)
            or not isinstance(model.get("id"), str)
            or _model_operation_support(model, "native_anthropic") is not True
        ):
            continue
        features = model.get("feature_capabilities")
        feature = features.get("messages_web_search") if isinstance(features, dict) else None
        if feature is True:
            supported.append(_model_key(model))
        elif feature is None:
            legacy.append(_model_key(model))
    return supported or legacy


def _changes(
    endpoint: str, mode: DshSearchMode, model: str | None, fetch: DshFetchMode
) -> dict[str, dict]:
    url = urlsplit(endpoint)
    if (
        url.scheme not in ("https", "http")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("DSH needs an HTTP(S) server URL without credentials, query or fragment.")
    messages = endpoint.rstrip("/") + "/api/anthropic/v1"
    key = "ROUTER_MAESTRO_API_KEY"
    # These IDs belong to the DSH plugins. The RM server selects the actual retrieval provider.
    web = {"searchProvider": "deepseek-search-api"}
    changes: dict[str, dict] = {"web": web}
    if mode == DshSearchMode.MESSAGES:
        if not model:
            raise ValueError("Select a search model with native Anthropic Messages support.")
        web["searchProvider"] = "deepseek-official"
        changes["web-search-deepseek"] = {"baseURL": messages, "apiKeyEnv": key, "model": model}
    else:
        if model:
            raise ValueError("Only Messages search takes a model.")
        changes["web-deepseek-api"] = {
            "searchBaseURL": messages + "/tools",
            "searchApiKeyEnv": key,
            "sendOriginalQuestion": False,
        }
    if fetch == DshFetchMode.PROVIDER:
        web["fetchProvider"] = "deepseek-fetch-api"
        changes.setdefault("web-deepseek-api", {}).update(
            fetchBaseURL=messages + "/tools", fetchApiKeyEnv=key
        )
    elif fetch == DshFetchMode.HTTP:
        web["fetchProvider"] = "http"
    return changes


def _yaml() -> YAML:
    yaml = YAML(typ="rt")
    yaml.preserve_quotes = True
    yaml.width = 4096
    return yaml


def _dump(rows: list) -> str:
    output = StringIO()
    _yaml().dump(rows, output)
    return output.getvalue()


def _merge_patch(source: str, changes: dict[str, dict]) -> str:
    """Replace only the selected top-level rows. Leave other plugins and !!js intact."""
    rows = _yaml().load(source)
    if rows is None:
        if any(line.strip() and not line.lstrip().startswith("#") for line in source.splitlines()):
            raise ValueError("Expected a DSH patch list.")
        changes["web"].setdefault("fetchProvider", "http")
        added = [{"id": key, "config": fields} for key, fields in changes.items()]
        return source + ("\n" if source and not source.endswith("\n") else "") + _dump(added)
    if not isinstance(rows, CommentedSeq):
        raise ValueError("Expected a list in cordis.patch.yml.")
    replacements: dict[str, int] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, CommentedMap):
            raise ValueError("Expected a list of DSH patch entries.")
        key = row.get("id")
        if not isinstance(key, str) or key not in changes:
            continue
        if key in replacements or "insert" in row or row.get("disabled"):
            raise ValueError(f"Cannot merge duplicate, inserted or disabled DSH row '{key}'.")
        config = row.get("config", CommentedMap())
        if not isinstance(config, CommentedMap):
            raise ValueError(f"DSH row '{key}' requires a static configuration mapping.")
        if key == "web-search-deepseek" and config.get("apiKey"):
            raise ValueError("Remove the inline DSH search key before changing its destination.")
        if key == "web-deepseek-api" and (
            config.get("apiKey")
            or ("searchBaseURL" in changes[key] and config.get("searchApiKey"))
            or ("fetchBaseURL" in changes[key] and config.get("fetchApiKey"))
        ):
            raise ValueError("Remove the inline DSH search key before changing its destination.")
        if key == "web" and "fetchProvider" not in config:
            changes[key].setdefault("fetchProvider", "http")
        replacements[key] = index

    if "web" not in replacements:
        changes["web"].setdefault("fetchProvider", "http")
    added = [
        {"id": key, "config": fields} for key, fields in changes.items() if key not in replacements
    ]
    if not rows or rows.fa.flow_style():
        for key, index in replacements.items():
            rows[index].setdefault("config", CommentedMap()).update(changes[key])
        rows.extend(added)
        return _dump(rows)

    # YAML owns parsing, but dumping a whole home patch rewrites unrelated MCP entries.
    column = rows.lc.col
    lines = source.splitlines(keepends=True)
    starts = []
    last = len(lines)
    for token in _yaml().scan(source):
        if isinstance(token, BlockEntryToken) and token.start_mark.column == column:
            starts.append(token.start_mark.line)
        elif isinstance(token, DocumentEndToken):
            last = token.start_mark.line
    if len(starts) != len(rows):
        raise ValueError("Cannot safely locate DSH patch entries.")
    starts.append(last)
    if added:
        if last and not lines[last - 1].endswith("\n"):
            lines[last - 1] += "\n"
        lines.insert(last, indent(_dump(added), " " * column))
    for key, index in sorted(replacements.items(), key=lambda pair: pair[1], reverse=True):
        if all(rows[index].get("config", {}).get(k) == v for k, v in changes[key].items()):
            continue
        start, end = starts[index : index + 2]
        # Reparse a single row so comments belonging to the next entry stay in place.
        while end > start and (
            not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")
        ):
            end -= 1
        original = _yaml().load("".join(lines[start:end]))[0]
        config = original.setdefault("config", CommentedMap())
        config.update(changes[key])
        lines[start:end] = [indent(_dump([original]), " " * column)]
    return "".join(lines)


@dataclass(frozen=True, slots=True)
class DshSearchResult:
    preview: str
    backup: Path | None


def configure_dsh_search(
    path: Path,
    *,
    endpoint: str,
    mode: DshSearchMode,
    model: str | None = None,
    fetch: DshFetchMode = DshFetchMode.KEEP,
    apply: bool = False,
) -> DshSearchResult:
    """Show only managed fields. Never include unrelated patch contents in the portal."""
    changes = _changes(endpoint, mode, model, fetch)
    try:
        original = path.read_bytes().decode("utf-8") if path.exists() else ""
        merged = _merge_patch(original, changes)
        _yaml().load(merged)
    except (YAMLError, UnicodeError) as error:
        raise ValueError(
            "Invalid DSH cordis.patch.yml. The original file was preserved."
        ) from error

    preview = _dump([{"id": key, "config": fields} for key, fields in changes.items()])
    backup = None
    if apply and merged != original:
        if path.exists():
            backup = path.with_suffix(f".yml.backup.{datetime.now():%Y%m%d_%H%M%S_%f}")
            write_text_owner_only(backup, original)
        write_text_owner_only(path, merged)
    return DshSearchResult(preview, backup)
