"""Context configuration for remote deployments."""

import json
from functools import cache
from importlib.resources import files

from pydantic import BaseModel, Field


@cache
def _alias_defaults() -> dict[str, str]:
    resource = files("router_maestro.config").joinpath("default_model_aliases.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def default_model_aliases() -> dict[str, str]:
    """Seed a context once. An explicitly saved empty mapping stays empty."""
    return _alias_defaults().copy()


class ModelAliases(BaseModel):
    """Editable mappings at one revision, safe to send without context credentials."""

    revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_aliases: dict[str, str]


class ContextConfig(BaseModel):
    """Configuration for a single deployment context."""

    endpoint: str = Field(..., description="API endpoint URL")
    api_key: str | None = Field(default=None, description="API key for authentication")
    model_aliases: dict[str, str] = Field(
        default_factory=default_model_aliases, description="Client ID to provider/model mappings"
    )


class ContextsConfig(BaseModel):
    """Root configuration for deployment contexts."""

    current: str = Field(default="local", description="Currently active context name")
    contexts: dict[str, ContextConfig] = Field(
        default_factory=dict, description="Available contexts"
    )

    @classmethod
    def get_default(cls) -> ContextsConfig:
        """Get default configuration with local context."""
        return cls(
            current="local",
            contexts={
                "local": ContextConfig(endpoint="http://localhost:8080"),
            },
        )
