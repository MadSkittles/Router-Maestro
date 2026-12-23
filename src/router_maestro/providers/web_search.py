"""Web retrieval is a provider capability independent of generation models."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, field_validator


@dataclass(frozen=True, slots=True)
class WebQuery:
    """A single search, with normalized filters independent of upstream syntax."""

    text: str
    count: int
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    recency_days: int | None = None


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    summary: str = ""
    date: str | None = None

    @field_validator("title", "snippet", "summary", mode="before")
    @classmethod
    def _null_to_empty(cls, value: object) -> object:
        return "" if value is None else value

    @property
    def excerpt(self) -> str:
        return self.summary.strip() or self.snippet.strip() or self.title.strip()


class SearchResults(BaseModel):
    results: list[SearchResult]


class WebPage(BaseModel):
    title: str
    content: str

    @field_validator("title", mode="before")
    @classmethod
    def _null_title_to_empty(cls, value: object) -> object:
        return "" if value is None else value


@runtime_checkable
class WebSearchProvider(Protocol):
    name: str

    async def search_web(self, query: WebQuery) -> list[SearchResult]: ...


@runtime_checkable
class WebQueryValidator(Protocol):
    """Optional local validation before issuing any requests in a batch."""

    def validate_web_query(self, query: WebQuery) -> None: ...


@runtime_checkable
class WebFetchProvider(Protocol):
    """Optional page retrieval for clients that open or search inside a result."""

    async def fetch_page(self, url: str) -> WebPage: ...
