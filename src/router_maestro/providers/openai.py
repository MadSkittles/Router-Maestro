"""OpenAI provider implementation."""

from collections.abc import AsyncIterable, Mapping
from typing import cast

import httpx

from router_maestro.auth import ApiKeyCredential, AuthManager, AuthType
from router_maestro.providers.base import ModelInfo, ProviderError, ProviderFailureKind
from router_maestro.providers.openai_base import OpenAIChatProvider, _request_audit
from router_maestro.utils import get_logger

logger = get_logger("providers.openai")

OPENAI_API_URL = "https://api.openai.com/v1"
OPENAI_DECISIONS_TIMEOUT = httpx.Timeout(connect=30.0, read=120.0, write=120.0, pool=30.0)


class OpenAIProvider(OpenAIChatProvider):
    """OpenAI official provider."""

    name = "openai"
    supports_responses = True

    def __init__(self, base_url: str = OPENAI_API_URL) -> None:
        super().__init__(base_url=base_url, logger=logger)
        self.auth_manager = AuthManager()

    def is_authenticated(self) -> bool:
        """Check if authenticated with OpenAI."""
        cred = self.auth_manager.get_credential("openai")
        return cred is not None and cred.type == AuthType.API_KEY

    def _get_api_key(self) -> str:
        """Get the API key."""
        cred = self.auth_manager.get_credential("openai")
        if not cred or cred.type != AuthType.API_KEY:
            logger.error("Not authenticated with OpenAI")
            raise ProviderError(
                "Not authenticated with OpenAI",
                status_code=401,
                kind=ProviderFailureKind.AUTHENTICATION,
                provider=self.name,
            )
        return cast(ApiKeyCredential, cred).key

    def _get_headers(self) -> dict[str, str]:
        """Get headers for OpenAI API requests."""
        return {
            "Authorization": f"Bearer {self._get_api_key()}",
            "Content-Type": "application/json",
        }

    async def decisions_request(
        self,
        *,
        downstream_headers: Mapping[str, str],
        content: AsyncIterable[bytes],
    ) -> httpx.Response:
        """原样转发一次 Decisions API 请求，只替换上游认证。"""
        normalized_headers = {name.lower(): value for name, value in downstream_headers.items()}
        headers = {
            "Authorization": f"Bearer {self._get_api_key()}",
            "Accept": normalized_headers.get("accept", "application/json"),
        }
        for name in ("content-type", "content-length"):
            value = normalized_headers.get(name)
            if value:
                headers[name] = value

        try:
            async with self._http_client_pool.lease() as client:
                return await client.post(
                    f"{self.base_url}/decisions",
                    headers=headers,
                    content=content,
                    timeout=OPENAI_DECISIONS_TIMEOUT,
                )
        except httpx.TimeoutException as error:
            self._raise_timeout_error("OpenAI Decisions API", error, logger, provider=self.name)
        except httpx.HTTPError as error:
            self._raise_http_error("OpenAI Decisions API", error, logger, provider=self.name)

    async def list_models(self) -> list[ModelInfo]:
        """List available OpenAI models."""
        logger.debug("Fetching OpenAI models")
        url = f"{self.base_url}/models"
        headers = self._get_headers()
        audit = _request_audit()
        if audit is not None:
            audit.record_upstream("GET", url, headers, None)
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(
                    url,
                    headers=headers,
                    timeout=30.0,
                )
                if audit is not None:
                    audit.record_upstream_response(
                        response.status_code,
                        dict(response.headers),
                        response.content,
                    )
                response.raise_for_status()
                model_ids = self._parse_model_catalog(response)

                models = []
                for model_id in model_ids:
                    # Filter to chat models
                    if any(x in model_id for x in ["gpt-", "o1-", "o3-"]):
                        models.append(
                            ModelInfo(
                                id=model_id,
                                name=model_id,
                                provider=self.name,
                            )
                        )
                logger.info("Fetched %d OpenAI models", len(models))
                return models
            except httpx.HTTPError as e:
                status_code = (
                    e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
                )
                logger.warning(
                    "Failed to list OpenAI models, using defaults (%s, status=%s)",
                    type(e).__name__,
                    status_code,
                )
                # Return default models on error
                return [
                    ModelInfo(id="gpt-4o", name="GPT-4o", provider=self.name),
                    ModelInfo(id="gpt-4o-mini", name="GPT-4o Mini", provider=self.name),
                    ModelInfo(id="gpt-4-turbo", name="GPT-4 Turbo", provider=self.name),
                ]
