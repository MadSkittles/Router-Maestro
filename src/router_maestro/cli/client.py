"""Admin client for CLI operations.

All CLI commands use HTTP API to communicate with the server.
This ensures consistent behavior between local and remote contexts.
"""

import httpx

from router_maestro.auth.discovery import ProviderAuthDefinition
from router_maestro.config import load_contexts_config
from router_maestro.config.contexts import ModelAliases
from router_maestro.config.priorities import SearchProviderInfo, SearchProviders


class AdminClientError(Exception):
    """Error from admin client operations."""

    pass


class ServerNotRunningError(AdminClientError):
    """Server is not running."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        super().__init__(
            f"Server is not running at {endpoint}. Start it with: router-maestro server start"
        )


class AdminConfigConflictError(AdminClientError):
    """A runtime configuration mutation used a stale content revision."""

    def __init__(self, current_revision: str | None) -> None:
        self.current_revision = current_revision
        super().__init__("Runtime configuration changed; refresh and retry")


class ModelAliasError(AdminClientError):
    """Actionable error shared by the CLI and loopback portal."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


async def request_search_providers(
    client: httpx.AsyncClient, endpoint: str, headers: dict[str, str]
) -> list[SearchProviderInfo]:
    """Use the selected server's live provider list in both configuration clients."""
    try:
        response = await client.get(
            f"{endpoint.rstrip('/')}/api/admin/web-search/providers", headers=headers
        )
        if response.status_code == 404:
            raise AdminClientError("Update this Router-Maestro server to manage web search.")
        response.raise_for_status()
        return SearchProviders.model_validate_json(response.content).providers
    except (httpx.HTTPError, ValueError) as error:
        raise AdminClientError("Could not load connected web search providers.") from error


def _response_detail(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    detail = body.get("detail") if isinstance(body, dict) else None
    return detail if isinstance(detail, str) and detail else None


async def request_model_aliases(
    client: httpx.AsyncClient,
    endpoint: str,
    headers: dict[str, str],
    update: ModelAliases | None = None,
) -> ModelAliases:
    """Read or atomically replace the selected server's mapping snapshot."""
    url = f"{endpoint.rstrip('/')}/api/admin/model-aliases"
    try:
        if update is None:
            response = await client.get(url, headers=headers)
        else:
            response = await client.put(url, headers=headers, json=update.model_dump(mode="json"))
        if response.status_code == 404:
            raise ModelAliasError(404, "This server needs an update to manage model aliases.")
        if response.status_code in (401, 403):
            raise ModelAliasError(
                response.status_code,
                _response_detail(response) or "Authentication failed for this server.",
            )
        if response.status_code in (409, 422, 503):
            default_message = (
                "Model catalog unavailable. Refresh and retry."
                if response.status_code == 503
                else "Invalid model alias configuration."
            )
            raise ModelAliasError(
                response.status_code,
                _response_detail(response) or default_message,
            )
        response.raise_for_status()
        return ModelAliases.model_validate_json(response.content)
    except (httpx.HTTPError, ValueError) as error:
        raise ModelAliasError(502, "Could not load or save this server's model aliases.") from error


class AdminClient:
    """HTTP client for server admin operations.

    All operations go through the HTTP API, ensuring consistent behavior
    whether connecting to a local or remote server.
    """

    def __init__(self, endpoint: str, api_key: str | None) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key

    def _get_headers(self) -> dict[str, str]:
        """Get headers for API requests."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _handle_connection_error(self, e: Exception) -> None:
        """Handle connection errors with helpful messages."""
        if isinstance(e, httpx.ConnectError):
            raise ServerNotRunningError(self.endpoint) from e
        raise AdminClientError(f"Request failed: {e}") from e

    async def list_auth(self) -> list[dict]:
        """List authenticated providers.

        Returns:
            List of dicts with provider, auth_type, status
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.endpoint}/api/admin/auth",
                    headers=self._get_headers(),
                )
                response.raise_for_status()
                data = response.json()
                return data.get("providers", [])
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return []  # unreachable, for type checker

    async def list_auth_providers(self) -> tuple[ProviderAuthDefinition, ...]:
        """List typed provider authentication definitions exposed by the server."""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.endpoint}/api/admin/auth/providers",
                    headers=self._get_headers(),
                )
                response.raise_for_status()
                records = response.json().get("providers", [])
                return tuple(ProviderAuthDefinition.from_mapping(record) for record in records)
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return ()  # unreachable, for type checker

    async def login_oauth(self, provider: str) -> dict:
        """Initiate OAuth login.

        Args:
            provider: Provider name (e.g., 'github-copilot')

        Returns:
            Dict with session_id, user_code, verification_uri, expires_in
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.endpoint}/api/admin/auth/login",
                    headers=self._get_headers(),
                    json={"provider": provider},
                )
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return {}

    async def login_api_key(self, provider: str, api_key: str) -> bool:
        """Login with API key.

        Args:
            provider: Provider name
            api_key: API key

        Returns:
            True if successful
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.endpoint}/api/admin/auth/login",
                    headers=self._get_headers(),
                    json={"provider": provider, "api_key": api_key},
                )
                response.raise_for_status()
                data = response.json()
                return data.get("success", False)
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return False

    async def logout(self, provider: str) -> bool:
        """Logout from a provider.

        Args:
            provider: Provider name

        Returns:
            True if successful
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.delete(
                    f"{self.endpoint}/api/admin/auth/{provider}",
                    headers=self._get_headers(),
                )
                if response.status_code == 404:
                    return False
                response.raise_for_status()
                data = response.json()
                return data.get("success", False)
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return False

    async def poll_oauth_status(self, session_id: str) -> dict:
        """Poll OAuth session status.

        Args:
            session_id: Session ID from login_oauth

        Returns:
            Dict with status ('pending', 'complete', 'expired', 'error') and optional error
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.endpoint}/api/admin/auth/oauth/status/{session_id}",
                    headers=self._get_headers(),
                )
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return {}

    async def list_models(self) -> list[dict]:
        """List available models.

        Returns:
            List of dicts with provider, id, name
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.endpoint}/api/admin/models",
                    headers=self._get_headers(),
                )
                response.raise_for_status()
                data = response.json()
                return data.get("models", [])
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return []

    async def refresh_models(self) -> bool:
        """Refresh the models cache on the server.

        Returns:
            True if successful
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.endpoint}/api/admin/models/refresh",
                    headers=self._get_headers(),
                )
                response.raise_for_status()
                return True
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return False

    async def model_aliases(self, update: ModelAliases | None = None) -> ModelAliases:
        """Read or update the mapping table of this server."""
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                return await request_model_aliases(
                    client, self.endpoint, self._get_headers(), update
                )
        except ModelAliasError as error:
            if isinstance(error.__cause__, httpx.ConnectError):
                raise ServerNotRunningError(self.endpoint) from error.__cause__
            raise

    async def get_priorities(self) -> dict:
        """Get priority configuration.

        Returns:
            Dict with priorities list and fallback config
        """
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{self.endpoint}/api/admin/priorities",
                    headers=self._get_headers(),
                )
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return {}

    async def get_runtime_config(self) -> dict:
        """Get the complete versioned runtime configuration."""
        return await self.get_priorities()

    async def list_search_providers(self) -> list[SearchProviderInfo]:
        async with httpx.AsyncClient() as client:
            return await request_search_providers(client, self.endpoint, self._get_headers())

    async def patch_runtime_config(self, *, config: dict, revision: str) -> dict:
        """Replace runtime configuration when revision is still current."""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.patch(
                    f"{self.endpoint}/api/admin/priorities",
                    headers=self._get_headers(),
                    json={**config, "revision": revision},
                )
                if response.status_code == 409:
                    current_revision = None
                    try:
                        detail = response.json().get("detail", {})
                        current_revision = detail.get("current_revision")
                    except (TypeError, ValueError):
                        pass
                    raise AdminConfigConflictError(current_revision)
                if response.status_code == 422:
                    raise AdminClientError(_response_detail(response) or "Invalid runtime config")
                response.raise_for_status()
                return response.json()
        except AdminConfigConflictError:
            raise
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return {}

    async def set_priorities(self, priorities: list[str], fallback: dict | None = None) -> bool:
        """Set priority configuration.

        Args:
            priorities: List of model keys (provider/model)
            fallback: Optional fallback configuration

        Returns:
            True if successful
        """
        current = await self.get_runtime_config()
        revision = current.pop("revision")
        current["priorities"] = priorities
        if fallback is not None:
            current["fallback"] = fallback
        await self.patch_runtime_config(config=current, revision=revision)
        return True

    async def test_connection(self) -> dict:
        """Test connection to the server.

        Returns:
            Dict with server info (name, version, status)

        Raises:
            ServerNotRunningError: If server is not running
        """
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    f"{self.endpoint}/",
                    headers=self._get_headers(),
                )
                response.raise_for_status()
                return response.json()
        except httpx.HTTPError as e:
            self._handle_connection_error(e)
            return {}


def get_admin_client() -> AdminClient:
    """Get admin client for current context.

    Returns:
        AdminClient configured with current context's endpoint and API key
    """
    config = load_contexts_config()
    ctx = config.contexts.get(config.current)

    if not ctx:
        # Fallback to default local endpoint
        return AdminClient("http://localhost:8080", None)

    return AdminClient(ctx.endpoint, ctx.api_key)


def get_current_endpoint() -> str:
    """Get the endpoint for the current context.

    Returns:
        The endpoint URL
    """
    config = load_contexts_config()
    ctx = config.contexts.get(config.current)
    return ctx.endpoint if ctx else "http://localhost:8080"
