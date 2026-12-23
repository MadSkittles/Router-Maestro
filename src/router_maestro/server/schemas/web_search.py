"""Standalone retrieval requests and Codex Alpha Search wire types."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Domain = Annotated[str, Field(min_length=1, max_length=253)]
Domains = Annotated[list[Domain], Field(max_length=32)]
Reference = Annotated[str, Field(min_length=1, max_length=8192)]


class WebSearchRequest(BaseModel):
    """The subset of the standalone Search API used by DSH."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, max_length=10000, pattern=r"\S")
    count: int = Field(default=10, ge=1, le=50)
    need_content: bool = False
    ori_question: str | None = Field(default=None, max_length=100_000, exclude=True)


class WebFetchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    url: str = Field(min_length=1, max_length=8192)


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    q: str = Field(min_length=1, max_length=10000)
    domains: Domains | None = None
    recency: int | None = Field(default=None, ge=0, le=36500)

    @field_validator("q")
    @classmethod
    def non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Expected a search query")
        return value


class OpenPage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    ref_id: Reference
    lineno: int | None = Field(default=None, ge=0)


class FindInPage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    ref_id: Reference
    pattern: str = Field(min_length=1, max_length=1024)


class SearchCommands(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    search_query: list[SearchQuery] = Field(default_factory=list, max_length=8)
    open: list[OpenPage] = Field(default_factory=list, max_length=8)
    find: list[FindInPage] = Field(default_factory=list, max_length=8)
    response_length: Literal["short", "medium", "long"] = "medium"

    @field_validator("search_query", "open", "find", mode="before")
    @classmethod
    def _null_list_to_empty(cls, value: object) -> object:
        return [] if value is None else value

    @field_validator("response_length", mode="before")
    @classmethod
    def _null_response_length(cls, value: object) -> object:
        return "medium" if value is None else value

    @model_validator(mode="after")
    def check_operation_count(self) -> Self:
        if not 1 <= len(self.search_query) + len(self.open) + len(self.find) <= 8:
            raise ValueError("Expected one to eight search, open or find operations")
        return self


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    allowed_domains: Domains | None = None
    blocked_domains: Domains | None = None


class SearchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    external_web_access: bool | Literal["cached", "indexed", "live"]
    filters: SearchFilters = Field(default_factory=SearchFilters)
    search_context_size: Literal["low", "medium", "high"] = "medium"
    allowed_callers: list[str] | None = None
    image_settings: dict | None = None
    user_location: dict | None = None

    @field_validator("filters", mode="before")
    @classmethod
    def _null_filters(cls, value: object) -> object:
        return SearchFilters() if value is None else value

    @field_validator("search_context_size", mode="before")
    @classmethod
    def _null_context_size(cls, value: object) -> object:
        return "medium" if value is None else value


class AlphaSearchRequest(BaseModel):
    model_config = ConfigDict(strict=True)

    id: str = Field(min_length=1, max_length=256)
    commands: SearchCommands
    settings: SearchSettings
    max_output_tokens: int = Field(default=10000, gt=0)

    @field_validator("max_output_tokens", mode="before")
    @classmethod
    def _null_max_output_tokens(cls, value: object) -> object:
        return 10000 if value is None else value


class TextResult(BaseModel):
    type: Literal["text_result"] = "text_result"
    ref_id: str
    url: str
    title: str
    snippet: str


class AlphaSearchResponse(BaseModel):
    output: str
    results: list[TextResult]
