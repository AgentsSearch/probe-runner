"""API key and OAuth registry for auto-injecting MCP server auth."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "server_auth.json"

_registry: dict | None = None
_registry_path: Path | None = None

# Cache OAuth providers per hostname to reuse token storage across calls
_oauth_providers: dict[str, object] = {}


def _load_registry(_path: Path | None = None) -> dict:
    """Load the registry from disk (or return cached copy)."""
    global _registry, _registry_path
    path = _path or _DEFAULT_PATH

    if _registry is not None and _registry_path == path:
        return _registry

    try:
        _registry = json.loads(path.read_text())
    except FileNotFoundError:
        logger.warning("Auth registry file not found: %s", path)
        _registry = {}
    except json.JSONDecodeError as exc:
        logger.warning("Auth registry file is invalid JSON: %s — %s", path, exc)
        _registry = {}

    _registry_path = path
    return _registry


def get_auth_headers(url: str, *, _path: Path | None = None) -> dict[str, str]:
    """Return auth headers for the given URL based on the registry.

    Looks up the hostname in server_auth.json, reads the env var,
    and returns {header_name: value} or {} if no match / env var missing.
    Only handles api_key entries; OAuth entries are handled by get_oauth_provider().
    """
    hostname = urlparse(url).hostname
    if not hostname:
        return {}

    registry = _load_registry(_path)
    entry = registry.get(hostname)
    if not entry:
        # Fallback: check suffix-match entries (e.g. "apify.actor" matches "foo.apify.actor")
        for key, candidate in registry.items():
            if candidate.get("match") == "suffix" and hostname.endswith(key):
                entry = candidate
                break
    if not entry:
        return {}

    # Skip OAuth entries — those are handled by get_oauth_provider()
    auth_type = entry.get("auth_type", "api_key")
    if auth_type != "api_key":
        return {}

    header_name = entry.get("header")
    env_var = entry.get("env_var")
    if not header_name or not env_var:
        logger.warning("Incomplete auth entry for %s — need 'header' and 'env_var'", hostname)
        return {}

    value = os.environ.get(env_var)
    if not value:
        logger.warning(
            "Env var %s not set for %s — skipping auto-inject", env_var, hostname
        )
        return {}

    prefix = entry.get("prefix", "")
    full_value = f"{prefix} {value}".strip() if prefix else value

    logger.info("Auto-injecting %s header for %s", header_name, hostname)
    return {header_name: full_value}


def get_oauth_provider(url: str, *, _path: Path | None = None) -> object | None:
    """Return an OAuth provider for the given URL, or None.

    Looks up the hostname in server_auth.json for oauth_client_credentials entries,
    reads client_id and client_secret from env vars, and returns a
    ClientCredentialsOAuthProvider instance (which is an httpx.Auth).
    """
    hostname = urlparse(url).hostname
    if not hostname:
        return None

    registry = _load_registry(_path)
    entry = registry.get(hostname)
    if not entry:
        for key, candidate in registry.items():
            if candidate.get("match") == "suffix" and hostname.endswith(key):
                entry = candidate
                break
    if not entry:
        return None

    auth_type = entry.get("auth_type", "api_key")
    if auth_type != "oauth_client_credentials":
        return None

    client_id_env = entry.get("client_id_env")
    client_secret_env = entry.get("client_secret_env")
    if not client_id_env or not client_secret_env:
        logger.warning(
            "Incomplete OAuth entry for %s — need 'client_id_env' and 'client_secret_env'",
            hostname,
        )
        return None

    client_id = os.environ.get(client_id_env)
    client_secret = os.environ.get(client_secret_env)
    if not client_id or not client_secret:
        logger.warning(
            "OAuth env vars (%s, %s) not set for %s — skipping OAuth",
            client_id_env,
            client_secret_env,
            hostname,
        )
        return None

    # Return cached provider if we already built one for this hostname
    if hostname in _oauth_providers:
        return _oauth_providers[hostname]

    from mcp.client.auth.extensions.client_credentials import ClientCredentialsOAuthProvider

    scopes = entry.get("scopes")
    storage = InMemoryTokenStorage()

    provider = ClientCredentialsOAuthProvider(
        server_url=url,
        storage=storage,
        client_id=client_id,
        client_secret=client_secret,
        scopes=scopes,
    )

    _oauth_providers[hostname] = provider
    logger.info("Created OAuth provider for %s", hostname)
    return provider


class InMemoryTokenStorage:
    """Simple dict-backed token storage for OAuth providers."""

    def __init__(self):
        self._tokens = None
        self._client_info = None

    async def get_tokens(self):
        return self._tokens

    async def set_tokens(self, tokens):
        self._tokens = tokens

    async def get_client_info(self):
        return self._client_info

    async def set_client_info(self, client_info):
        self._client_info = client_info


def get_smithery_config(url: str, *, _path: Path | None = None) -> dict | None:
    """Return per-service config dict for Smithery .run.tools servers, or None.

    Looks up the hostname in server_auth.json for smithery_config entries,
    reads env vars for each config field, and returns the config dict.
    Returns None if no match, not a smithery_config entry, or required fields missing.
    """
    hostname = urlparse(url).hostname
    if not hostname:
        return None

    registry = _load_registry(_path)
    entry = registry.get(hostname)
    if not entry:
        return None

    if entry.get("auth_type") != "smithery_config":
        return None

    config_fields = entry.get("config_fields", {})
    if not config_fields:
        # Empty config_fields means the server needs a config param but no specific fields.
        # Return empty dict so ?config=e30= (base64 of "{}") gets injected.
        return {}

    config = {}
    for field_name, field_spec in config_fields.items():
        env_var = field_spec.get("env_var")
        default = field_spec.get("default")
        value = os.environ.get(env_var) if env_var else None
        if value:
            config[field_name] = value
        elif default is not None:
            config[field_name] = default
        elif field_spec.get("required", False):
            logger.warning(
                "Required env var %s not set for %s config field '%s' — skipping config",
                env_var, hostname, field_name,
            )
            return None

    return config


def reset_registry() -> None:
    """Clear the cached registry (for tests)."""
    global _registry, _registry_path
    _registry = None
    _registry_path = None
    _oauth_providers.clear()
