"""Resolve context mappings without inserting synthetic models into the catalog."""

from collections.abc import Mapping

from router_maestro.providers.base import ModelInfo
from router_maestro.utils.model_match import (
    match_model_family,
    normalize_model_id,
    normalize_model_identity,
)

Catalog = Mapping[str, tuple[str, ModelInfo]]
_RESERVED = {"router-maestro", "router-maestro[1m]", "test"}


def _scope(key: str) -> tuple[str, str]:
    provider, sep, name = key.partition("/")
    return (provider.casefold(), name) if sep else ("", key)


def _canonical(key: str, catalog: Catalog) -> bool:
    entry = catalog.get(key)
    return entry is not None and f"{entry[0]}/{entry[1].id}" == key and not entry[1].virtual


def _is_exact_bare_pin(alias: str, target: str, catalog: Catalog) -> bool:
    return "/" not in alias and _canonical(target, catalog) and catalog[target][1].id == alias


def _is_bare_pin(alias: str, target: str, catalog: Catalog) -> bool:
    return (
        "/" not in alias
        and _canonical(target, catalog)
        and normalize_model_identity(catalog[target][1].id) == normalize_model_identity(alias)
    )


def validate_model_aliases(
    aliases: Mapping[str, str], previous: Mapping[str, str], catalog: Catalog
) -> None:
    """Validate edits against live models. Offline defaults must remain removable."""
    seen: set[str] = set()
    real = {normalize_model_id(key) for key in catalog}
    for alias, target in aliases.items():
        scope, name = _scope(alias)
        identity = normalize_model_id(alias)
        if (
            not name
            or not alias.isprintable()
            or alias != alias.strip()
            or any(not part.strip() or part != part.strip() for part in alias.split("/"))
            or identity in _RESERVED
            or normalize_model_id(name) in _RESERVED
        ):
            raise ValueError(f"Invalid or reserved model ID {alias!r}")
        if identity in seen:
            raise ValueError(f"Duplicate model alias {alias!r}")
        seen.add(identity)
        if previous.get(alias) == target:
            continue
        if not _canonical(target, catalog):
            raise ValueError(f"Select an available provider/model target for {alias!r}")
        if identity in real and not _is_exact_bare_pin(alias, target, catalog):
            raise ValueError(f"Alias {alias!r} conflicts with a provider model ID")
        if scope and scope != _scope(target)[0]:
            raise ValueError(f"Qualified alias {alias!r} must stay within its provider")


def resolve_model_alias(query: str, aliases: Mapping[str, str], catalog: Catalog) -> str | None:
    """Return a qualified target or defer to normal provider resolution.

    Exact identities and dated catalog families stay with the catalog. A saved
    bare pin may select the provider of that same ID, never a different model.
    """
    if not aliases or query in _RESERVED or any(not part for part in query.split("/")):
        return None
    # Keep the exact catalog path cheap even when providers list thousands
    # of models. The only exception is a pin to the same bare upstream ID.
    if query in catalog:
        if "/" not in query:
            target = aliases.get(query)
            if target is not None and _is_bare_pin(query, target, catalog):
                if catalog[target][1].id == query:
                    return target
            for alias, candidate_target in aliases.items():
                if _is_bare_pin(alias, candidate_target, catalog):
                    if catalog[candidate_target][1].id == query:
                        return candidate_target
        return None

    scope, name = _scope(query)
    query_identity = normalize_model_identity(name)
    family = normalize_model_id(name)
    real = {normalize_model_id(key) for key in catalog}
    candidates: dict[str, str] = {}
    for alias, target in aliases.items():
        prefix, bare = _scope(alias)
        if prefix != scope or (prefix and prefix != _scope(target)[0]):
            continue
        if normalize_model_id(alias) in real:
            if not scope and _is_bare_pin(alias, target, catalog):
                if normalize_model_identity(alias) == query_identity:
                    return target
            continue
        key = normalize_model_id(bare)
        if key in _RESERVED:
            continue
        candidates[key] = target
    if not candidates or normalize_model_id(query) in real:
        return None

    # Antigravity uses both stable and preview IDs. Either spelling can be
    # configured independently. An exact family always wins over this variant.
    if family in candidates:
        return candidates[family]
    if family + "-preview" in candidates:
        return candidates[family + "-preview"]

    # Raw upstream IDs may contain a namespace of their own. Compare
    # those as-is, just like fuzzy_match_model does in the catalog.
    real_names = {
        normalize_model_id(model.id)
        for provider, model in catalog.values()
        if not scope or provider.casefold() == scope
    }
    match = match_model_family(family, real_names | candidates.keys())
    return candidates.get(match) if match is not None else None
